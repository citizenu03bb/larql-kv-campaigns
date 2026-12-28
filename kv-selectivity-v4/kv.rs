use larql_compute::KvIndex;
use larql_inference::{
    forward::hidden_to_raw_logits,
    vindex::{supports_direct_matvec_decode, CpuKvCache},
    InferenceWeights,
};
use larql_models::ModelArchitecture;
use larql_vindex::patch::core::base_checksum_from_manifest;
use ndarray::Array2;
use serde::Deserialize;
use serde_json::json;
use std::{
    env, fs,
    io::{self, BufRead, Write},
    path::Path,
};

type Error = Box<dyn std::error::Error>;
const BINDING: &str =
    "sha256-manifest:c53cc460e0809529289375db6a90d84d038586d7cc005f19e401c8264066987a";
const VOCAB: usize = 262144;
fn check_arch(a: &dyn ModelArchitecture) {
    assert_eq!(a.family(), "gemma4");
    assert_eq!(a.config().num_layers, 42);
    assert_eq!(a.config().hidden_size, 2560);
    assert!(a.has_per_layer_embeddings());
    assert_eq!(a.per_layer_embed_dim(), 256);
    assert_eq!(a.final_logit_softcapping(), Some(30.0));
    assert_eq!(a.sliding_window_size(), Some(512));
    for l in 0..42 {
        let global = l % 6 == 5;
        assert_eq!(
            a.kv_shared_source_layer(l),
            (l >= 24).then_some(if global { 23 } else { 22 })
        );
        assert_eq!(a.is_sliding_window_layer(l), !global);
        assert_eq!(a.head_dim_for_layer(l), if global { 512 } else { 256 });
        assert_eq!(a.num_kv_heads_for_layer(l), 2);
    }
}

fn save(file: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut fd = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(file)?;
    fd.write_all(bytes)?;
    fd.sync_all()
}

fn pack(cache: &CpuKvCache, n: usize) -> Vec<u8> {
    assert_eq!(cache.len(), 42);
    assert!(cache[24..].iter().all(Option::is_none));
    let mut out = Vec::new();
    for (l, pair) in cache[..24].iter().enumerate() {
        let (k, v) = pair.as_ref().unwrap();
        for m in [k, v] {
            assert_eq!(m.dim(), (n, if l % 6 == 5 { 1024 } else { 512 }));
            out.extend((l as u32).to_le_bytes());
            out.extend((m.ncols() as u32).to_le_bytes());
            for &x in m.iter() {
                assert!(x.is_finite());
                out.extend(x.to_le_bytes());
            }
        }
    }
    out
}

// Import the v1 source-only K/V layout. All lengths are fixed by the
// validated prompt and the Gemma geometry, never by file contents.
fn unpack(data: &[u8], n: usize) -> CpuKvCache {
    let mut rest = data;
    let mut cache: CpuKvCache = vec![None; 42];
    for (l, slot) in cache[..24].iter_mut().enumerate() {
        let cols = if l % 6 == 5 { 1024 } else { 512 };
        let mut read_matrix = || {
            assert_eq!(&rest[..4], &(l as u32).to_le_bytes());
            assert_eq!(&rest[4..8], &(cols as u32).to_le_bytes());
            let (block, tail) = rest[8..].split_at(n * cols * 4);
            rest = tail;
            Array2::from_shape_vec((n, cols), floats(block)).unwrap()
        };
        *slot = Some((read_matrix(), read_matrix()));
    }
    assert!(rest.is_empty());
    assert_eq!(pack(&cache, n), data);
    cache
}

fn floats(data: &[u8]) -> Vec<f32> {
    assert_eq!(data.len() % 4, 0);
    data.chunks_exact(4)
        .map(|p| {
            let v = f32::from_le_bytes(p.try_into().unwrap());
            assert!(v.is_finite());
            v
        })
        .collect()
}
fn main() -> Result<(), Error> {
    let args: Vec<_> = env::args().collect();
    assert_eq!(args.len(), 3);
    let path = Path::new(&args[1]);
    let mode = args[2].as_str();
    assert!(matches!(mode, "check" | "run"));
    let cfg = larql_vindex::load_vindex_config(path)?;
    assert_eq!(
        base_checksum_from_manifest(cfg.checksums.as_ref()).ok_or("no binding")?,
        BINDING
    );
    let arch = larql_vindex::arch_from_vindex_config(&cfg).ok_or("no arch")?;
    check_arch(arch.as_ref());
    if mode == "check" {
        return Ok(());
    }
    let dir = Path::new(mode);
    assert!(dir.symlink_metadata()?.is_dir());
    assert!(
        env::vars_os().all(|(k, _)| !k.to_string_lossy().starts_with("LARQL_") && k != "M2B_LAYER")
    );
    let mut weights = InferenceWeights::load(path, &cfg, &mut larql_vindex::SilentLoadCallbacks)?;
    let (model, src) = weights.as_quantised_parts_mut().ok_or("expected Q4K")?;
    let idx: &dyn KvIndex = src;
    assert!(!supports_direct_matvec_decode(model, idx));
    assert_eq!((model.num_layers, model.hidden_size), (42, 2560));
    let arch = model.arch.as_ref();
    check_arch(arch);
    assert!(model
        .tensors
        .contains_key(&arch.per_layer_embed_key().unwrap()));
    assert!(model
        .tensors
        .contains_key(&arch.per_layer_model_projection_key().unwrap()));
    assert!(model
        .vectors
        .contains_key(&arch.per_layer_projection_norm_key().unwrap()));
    for l in 0..42 {
        assert!(idx.ffn_row_overrides(l).unwrap_or_default().is_empty());
        assert!(model
            .tensors
            .contains_key(&arch.per_layer_input_gate_key(l).unwrap()));
        assert!(model
            .tensors
            .contains_key(&arch.per_layer_projection_key(l).unwrap()));
        assert!(model
            .vectors
            .contains_key(&arch.post_per_layer_input_norm_key(l).unwrap()));
    }

    let prepare = std::time::Instant::now();
    let decoder =
        larql_compute::kquant_forward::PreparedQuantFfnDecode::new(model, idx, 2_569_011_200)
            .ok_or("prepared decoder")?;
    assert_eq!(decoder.tensor_bytes(), 2_569_011_200);
    eprintln!(
        "prepare {} {}",
        prepare.elapsed().as_secs_f64() * 1000.0,
        decoder.tensor_bytes()
    );
    let mut total = 0;
    for line in io::stdin().lock().lines() {
        let q: Job = serde_json::from_str(&line?)?;
        let name = q.name;
        assert!(name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'));
        let mut n = q.n;
        assert!((1..=32).contains(&n) && !q.ids.is_empty() && q.free <= 6);
        let mut cache = unpack(&fs::read(dir.join(format!("{name}.input")))?, n);
        let mut next = 0;
        let mut count = 0;
        for i in 0..q.ids.len() + q.free {
            if i >= q.ids.len() && matches!(next, 1 | 106) {
                break;
            }
            let token = q.ids.get(i).copied().unwrap_or(next);
            total += 1;
            assert!(total <= MAX && token < VOCAB as u32 && n < 64);
            let (h, s) = decoder.step(token, &mut cache, n).ok_or("prepared step")?;
            assert_eq!(s.dequant_ms, 0.0);
            assert_eq!(h.dim(), (1, 2560));
            assert!(h.iter().all(|x| x.is_finite()));
            let z = hidden_to_raw_logits(model, &h);
            assert_eq!(z.len(), VOCAB);
            assert!(z.iter().all(|x| x.is_finite()));
            next = (1..VOCAB).fold(0, |b, j| if z[j] > z[b] { j } else { b }) as u32;
            n += 1;
            save(&dir.join(format!("{name}_{i}.kv")), &pack(&cache, n))?;
            save(
                &dir.join(format!("{name}_{i}.f32")),
                &z.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            )?;
            count += 1;
            eprintln!("{total} {name} {token} {next}");
        }
        println!("{}", json!([name, count]));
        io::stdout().flush()?;
    }
    Ok(())
}
#[derive(Deserialize)]
struct Job {
    name: String,
    n: usize,
    ids: Vec<u32>,
    free: usize,
}
const MAX: usize = 521;
#[test]
fn roundtrip() {
    let mut c: CpuKvCache = vec![None; 42];
    for l in 0..24 {
        let a = Array2::zeros((5, if l % 6 == 5 { 1024 } else { 512 }));
        c[l] = Some((a.clone(), a));
    }
    let b = pack(&c, 5);
    assert_eq!(pack(&unpack(&b, 5), 5), b);
}
#[test]
#[should_panic]
fn invalid() {
    floats(&f32::NAN.to_le_bytes());
}
