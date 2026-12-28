//! KV-Intersection v3. Imports never run a forward. The controller owns the
//! schedule, verdicts and budget. No model is loaded in "check" mode.
use larql_compute::KvIndex;
use larql_inference::{
    encode_prompt,
    forward::hidden_to_raw_logits,
    vindex::{
        predict_kquant_decode_step, predict_kquant_prefill, supports_direct_matvec_decode,
        CpuKvCache,
    },
    InferenceWeights,
};
use larql_models::ModelArchitecture;
use larql_vindex::patch::core::base_checksum_from_manifest;
use ndarray::{s, Array2};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    env, fs,
    io::{self, BufRead, Write},
    path::Path,
};

type Error = Box<dyn std::error::Error>;
const BINDING: &str =
    "sha256-manifest:c53cc460e0809529289375db6a90d84d038586d7cc005f19e401c8264066987a";
const VOCAB: usize = 262144;

#[derive(Deserialize)]
struct Input {
    phase: String,
    form: String,
    role: String,
    prompt: String,
    ids: Vec<u32>,
    i: usize,
    j: usize,
    #[serde(rename = "target")]
    _target: Vec<u32>,
    t: u32,
}

#[derive(Deserialize)]
struct Request {
    op: String,
    name: String,
    form: String,
    role: Option<String>,
    token: Option<u32>,
    pos: Option<usize>,
    base: Option<String>,
    s: Option<String>,
    p: Option<String>,
    cut: Option<usize>,
    split: Option<usize>,
}

struct Parent<'a> {
    row: &'a Input,
    cache: CpuKvCache,
    digest: [u8; 32],
    n: usize,
    next: u32,
}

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

fn historical(form: &str) -> bool {
    match form {
        "D1" | "D2" | "Q1" | "Q2" | "R1" | "R2" | "S1" | "S2" => true,
        "G1" | "H1" => false,
        _ => panic!("unplanned form"),
    }
}

// V3 fresh prompts use the receiver's actual prefill argmax, including
// on hybrids. Donor and target tokens never override this decision.
fn check_token(base: &Parent, token: u32) {
    if base.n == base.row.ids.len() {
        let expected = if historical(&base.row.form) {
            base.row.t
        } else {
            base.next
        };
        assert_eq!(token, expected);
    } else {
        assert_eq!(token, base.next);
        assert!(!matches!(token, 1 | 106));
    }
}

fn inputs(path: &Path, a: &dyn ModelArchitecture) -> Result<Vec<Input>, Error> {
    let tok = larql_vindex::load_vindex_tokenizer(path)?;
    let rows: Vec<Input> = serde_json::from_slice(&fs::read("inputs.json")?)?;
    assert!((1..=32).contains(&rows.len()));
    let mut keys = HashSet::new();
    for (k, r) in rows.iter().enumerate() {
        assert_eq!(r.phase, "run");
        let old = historical(&r.form);
        assert!(
            matches!(r.role.as_str(), "A" | "B" | "C")
                || (r.role == "U" && matches!(r.form.as_str(), "D1" | "Q1"))
        );
        assert!(keys.insert((&r.form, &r.role)));
        assert_eq!(encode_prompt(&tok, a, &r.prompt)?, r.ids);
        assert!(0 < r.i && r.i < r.j && r.j <= r.ids.len());
        assert_eq!(r.ids[0], 2);
        assert!(!r.ids[1..].contains(&2) && r.ids.len() + 3 <= 512);
        assert!((r.t as usize) < VOCAB);
        for other in rows[..k].iter().filter(|o| o.form == r.form) {
            assert_eq!((r.i, r.j), (other.i, other.j));
            if old {
                assert_eq!(r.t, other.t);
            }
            assert_eq!(r.ids[..r.i], other.ids[..r.i]);
            assert_eq!(r.ids[r.j..], other.ids[r.j..]);
        }
    }
    Ok(rows)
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

// Import the v2 source-only K/V layout. All lengths are fixed by the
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

fn imported(r: &Input, name: &str) -> Result<(CpuKvCache, Vec<f32>), Error> {
    assert_eq!(name, format!("{}_{}", r.form, r.role));
    let bytes = fs::read(format!("parents/{name}.kv"))?;
    let logits = fs::read(format!("parents/{name}.f32"))?;
    assert_eq!(logits.len(), 4 * VOCAB);
    Ok((unpack(&bytes, r.ids.len()), floats(&logits)))
}

fn check_parent(parent: &Parent, child: &CpuKvCache) {
    let digest: [u8; 32] = Sha256::digest(pack(&parent.cache, parent.n)).into();
    assert_eq!(parent.digest, digest);
    for ((k, v), (x, y)) in parent.cache.iter().flatten().zip(child.iter().flatten()) {
        assert_ne!(k.as_ptr(), x.as_ptr());
        assert_ne!(v.as_ptr(), y.as_ptr());
    }
}

// Position-only cuts retain the v2 semantics. The only split allowed
// in v3 is the subject x upper source layers intersection (cut = n).
fn boundary(i: usize, j: usize, n: usize, cut: Option<usize>, split: Option<usize>) -> usize {
    let end = cut.unwrap_or(j);
    assert!(i < end && end <= n);
    if let Some(layer) = split {
        assert_eq!(layer, 12);
        assert_eq!(cut, Some(n));
    }
    end
}

// K is already rotated. Copy exact rows without re-rotation. Verification
// below uses an independent per-coordinate selector before AND after decode.
fn copy_blocks(
    cache: &mut CpuKvCache,
    s_src: &Parent,
    p_src: &Parent,
    i: usize,
    cut: usize,
    split: Option<usize>,
) {
    for (l, entry) in cache[..24].iter_mut().enumerate() {
        let (k, v) = entry.as_mut().unwrap();
        let (sk, sv) = s_src.cache[l].as_ref().unwrap();
        let (pk, pv) = p_src.cache[l].as_ref().unwrap();
        let j = match split {
            None => cut,
            Some(12) if l >= 12 => s_src.row.j,
            Some(12) => i,
            _ => panic!("invalid intersection"),
        };
        for (m, a, b) in [(k, sk, pk), (v, sv, pv)] {
            m.slice_mut(s![i..j, ..]).assign(&a.slice(s![i..j, ..]));
            m.slice_mut(s![j.., ..]).assign(&b.slice(s![j.., ..]));
        }
    }
}

fn matrix(cache: &CpuKvCache, l: usize, is_v: bool) -> &Array2<f32> {
    let pair = cache[l].as_ref().unwrap();
    if is_v {
        &pair.1
    } else {
        &pair.0
    }
}

fn verify_history(
    cache: &CpuKvCache,
    base: &Parent,
    s_src: &Parent,
    p_src: &Parent,
    cut: usize,
    split: Option<usize>,
) {
    for parent in [base, s_src, p_src] {
        check_parent(parent, cache);
    }
    for l in 0..24 {
        for v in [false, true] {
            let (m, r, s, p) = (
                matrix(cache, l, v),
                matrix(&base.cache, l, v),
                matrix(&s_src.cache, l, v),
                matrix(&p_src.cache, l, v),
            );
            for y in 0..base.n {
                for x in 0..r.ncols() {
                    let at = [y, x];
                    let expected = if y < base.row.i {
                        assert_eq!(r[at].to_bits(), s[at].to_bits());
                        assert_eq!(r[at].to_bits(), p[at].to_bits());
                        r[at]
                    } else if split.map_or(y < cut, |layer| l >= layer && y < base.row.j) {
                        s[at]
                    } else {
                        p[at]
                    };
                    assert_eq!(m[at].to_bits(), expected.to_bits());
                }
            }
        }
    }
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
    let rows = inputs(path, arch.as_ref())?;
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

    let mut parents: HashMap<String, Parent> = HashMap::new();
    let mut prefills = HashSet::new();
    let mut steps = 0;
    for line in io::stdin().lock().lines() {
        let q: Request = serde_json::from_str(&line?)?;
        let name = &q.name;
        assert!(
            !name.is_empty()
                && name
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        );
        assert!(!parents.contains_key(name));
        let file = |suffix| dir.join(format!("{name}.{suffix}"));
        for suffix in ["kv", "before.kv", "f32"] {
            assert!(!file(suffix).try_exists()?);
        }
        let (row, cache, n, z) = match q.op.as_str() {
            "prefill" | "import" => {
                let role = q.role.as_ref().unwrap();
                let r = rows
                    .iter()
                    .find(|r| r.form == q.form && &r.role == role)
                    .ok_or("row")?;
                assert!(prefills.insert((q.form.clone(), role.clone())));
                assert!(q.s.is_none() && q.p.is_none() && q.base.is_none());
                assert!(q.cut.is_none() && q.split.is_none() && prefills.len() <= 32);
                let from_v2 = historical(&r.form);
                assert_eq!(q.op == "import", from_v2);
                if from_v2 {
                    let (cache, z) = imported(r, name)?;
                    (r, cache, r.ids.len(), z)
                } else {
                    let (hidden, cache, _) = predict_kquant_prefill(model, &r.ids, idx);
                    assert_eq!(hidden.dim(), (r.ids.len(), 2560));
                    assert!(hidden.iter().all(|x| x.is_finite()));
                    let h = hidden.slice(s![-1.., ..]).to_owned();
                    (r, cache, r.ids.len(), hidden_to_raw_logits(model, &h))
                }
            }
            "step" => {
                steps += 1;
                assert!(steps <= 240);
                let base = &parents[q.base.as_ref().unwrap()];
                let (r, n, token) = (base.row, q.pos.unwrap(), q.token.unwrap());
                assert_eq!(r.form, q.form);
                assert_eq!(n, base.n);
                assert!(n < r.ids.len() + 3);
                check_token(base, token);
                let cut = boundary(r.i, r.j, n, q.cut, q.split);
                let mut cache = base.cache.clone();
                let (s_src, p_src) = match (&q.s, &q.p) {
                    (None, None) => {
                        assert!(q.cut.is_none() && q.split.is_none());
                        (base, base)
                    }
                    (Some(s_name), Some(p_name)) => {
                        assert_eq!(n, r.ids.len());
                        let (s_src, p_src) = (&parents[s_name], &parents[p_name]);
                        for parent in [s_src, p_src] {
                            assert_eq!(parent.row.form, r.form);
                            assert_eq!(parent.n, n);
                            assert_eq!(
                                (parent.row.i, parent.row.j, parent.row.ids.len()),
                                (r.i, r.j, n)
                            );
                        }
                        copy_blocks(&mut cache, s_src, p_src, r.i, cut, q.split);
                        (s_src, p_src)
                    }
                    _ => return Err("unpaired donors".into()),
                };
                verify_history(&cache, base, s_src, p_src, cut, q.split);
                save(&file("before.kv"), &pack(&cache, n))?;
                let h = predict_kquant_decode_step(model, token, idx, &mut cache, n)
                    .ok_or("decode")?
                    .0;
                verify_history(&cache, base, s_src, p_src, cut, q.split);
                assert_eq!(h.dim(), (1, 2560));
                assert!(h.iter().all(|x| x.is_finite()));
                (r, cache, n + 1, hidden_to_raw_logits(model, &h))
            }
            _ => return Err("bad op".into()),
        };
        assert_eq!(z.len(), VOCAB);
        assert!(z.iter().all(|x| x.is_finite()));
        let next = (1..VOCAB).fold(0, |best, i| if z[i] > z[best] { i } else { best }) as u32;
        let bytes = pack(&cache, n);
        save(&file("kv"), &bytes)?;
        save(
            &file("f32"),
            &z.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        )?;
        let digest = Sha256::digest(&bytes).into();
        parents.insert(
            name.clone(),
            Parent {
                row,
                cache,
                digest,
                n,
                next,
            },
        );
        println!("{}", json!({"name":name, "ok":true}));
        io::stdout().flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parent(row: &Input, shift: f32) -> Parent<'_> {
        let n = row.ids.len();
        let cache: CpuKvCache = (0..42)
            .map(|l| {
                if l >= 24 {
                    return None;
                }
                let size = (n, if l % 6 == 5 { 1024 } else { 512 });
                let make = |v: f32| {
                    Array2::from_shape_fn(size, |(r, c)| {
                        (l * 10000 + r * 1200 + c) as f32 + v + if r >= row.i { shift } else { 0.0 }
                    })
                };
                Some((make(0.), make(0.125)))
            })
            .collect();
        let digest = Sha256::digest(pack(&cache, n)).into();
        Parent {
            row,
            cache,
            digest,
            n,
            next: 0,
        }
    }
    fn row() -> Input {
        Input {
            phase: "run".into(),
            form: "D1".into(),
            role: "A".into(),
            prompt: "fixture".into(),
            ids: vec![2, 3, 4, 5, 6],
            i: 1,
            j: 3,
            _target: vec![7, 8],
            t: 7,
        }
    }
    #[test]
    fn exact_factorial_and_reverse() {
        let r = row();
        let a = parent(&r, 0.);
        let b = parent(&r, 17.);
        for s in [&a, &b] {
            for p in [&a, &b] {
                let mut x = a.cache.clone();
                let mut y = b.cache.clone();
                copy_blocks(&mut x, s, p, r.i, r.j, None);
                copy_blocks(&mut y, s, p, r.i, r.j, None);
                verify_history(&x, &a, s, p, r.j, None);
                verify_history(&y, &b, s, p, r.j, None);
                assert_eq!(pack(&x, 5), pack(&y, 5));
            }
        }
    }
    #[test]
    #[should_panic]
    fn reject_shifted_start() {
        let r = row();
        let a = parent(&r, 0.);
        let b = parent(&r, 17.);
        let mut x = a.cache.clone();
        copy_blocks(&mut x, &b, &a, r.i + 1, r.j, None);
        verify_history(&x, &a, &b, &a, r.j, None);
    }
    #[test]
    #[should_panic]
    fn reject_shared_slot_write() {
        let r = row();
        let mut x = parent(&r, 0.).cache;
        x[41] = x[23].clone();
        pack(&x, 5);
    }

    #[test]
    fn exact_shortened_extended_and_full_cuts() {
        let r = row();
        let a = parent(&r, 0.);
        let b = parent(&r, 5.);
        let c = parent(&r, 29.);
        let n = a.n;
        assert_eq!(boundary(r.i, r.j, n, None, None), r.j);
        for cut in [2, 4, 5] {
            let end = boundary(r.i, r.j, n, Some(cut), None);
            let mut x = a.cache.clone();
            copy_blocks(&mut x, &b, &c, r.i, end, None);
            verify_history(&x, &a, &b, &c, end, None);
            for layer in 0..24 {
                for v in [false, true] {
                    let at = |y| matrix(&x, layer, v)[[y, 3]];
                    assert_eq!(at(0), matrix(&a.cache, layer, v)[[0, 3]]);
                    assert_eq!(at(end - 1), matrix(&b.cache, layer, v)[[end - 1, 3]]);
                    if end < n {
                        assert_eq!(at(end), matrix(&c.cache, layer, v)[[end, 3]]);
                    }
                }
            }
        }
    }

    #[test]
    fn intersection_and_complement_exact() {
        let r = row();
        let receiver = parent(&r, 0.);
        let a = parent(&r, 17.);
        let b = parent(&r, 51.);
        let n = receiver.n;
        let end = boundary(r.i, r.j, n, Some(n), Some(12));
        for (inside, outside) in [(&a, &b), (&b, &a)] {
            let mut x = receiver.cache.clone();
            copy_blocks(&mut x, inside, outside, r.i, end, Some(12));
            verify_history(&x, &receiver, inside, outside, end, Some(12));
            for layer in 0..24 {
                for v in [false, true] {
                    for pos in 0..n {
                        // Fixture has R=[0,1), S=[1,3), P=[3,5).
                        let expected = match (pos, layer) {
                            (0, _) => &receiver,
                            (1 | 2, 12..=23) => inside,
                            _ => outside,
                        };
                        assert_eq!(
                            matrix(&x, layer, v).row(pos),
                            matrix(&expected.cache, layer, v).row(pos)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn hybrid_uses_each_receivers_native_token() {
        for form in ["G1", "H1"] {
            let mut r = row();
            r.form = form.into();
            let mut other = row();
            other.form = form.into();
            other.role = "B".into();
            let mut a = parent(&r, 0.);
            let mut b = parent(&other, 17.);
            a.next = 101;
            b.next = 102;
            for (base, donor) in [(&a, &b), (&b, &a)] {
                let mut x = base.cache.clone();
                copy_blocks(&mut x, donor, base, r.i, base.n, Some(12));
                verify_history(&x, base, donor, base, base.n, Some(12));
                check_token(base, base.next);
                assert!(std::panic::catch_unwind(|| check_token(base, donor.next)).is_err());
                assert!(std::panic::catch_unwind(|| check_token(base, r.t)).is_err());
            }
        }
        let r = row();
        let old = parent(&r, 0.);
        check_token(&old, r.t);
        assert!(std::panic::catch_unwind(|| check_token(&old, old.next)).is_err());
    }

    #[test]
    fn reject_invalid_boundaries() {
        let r = row();
        for (cut, split) in [
            (Some(1), None),
            (Some(6), None),
            (Some(4), Some(12)),
            (Some(5), Some(11)),
            (Some(5), Some(13)),
            (None, Some(12)),
            (Some(5), Some(0)),
            (Some(5), Some(24)),
        ] {
            assert!(
                std::panic::catch_unwind(|| boundary(r.i, r.j, r.ids.len(), cut, split)).is_err()
            );
        }
    }

    #[test]
    fn exact_import_and_reject_corruption() {
        let r = row();
        let a = parent(&r, 0.);
        let mut bytes = pack(&a.cache, a.n);
        bytes[8..12].copy_from_slice(&(-0.0f32).to_le_bytes());
        assert_eq!(pack(&unpack(&bytes, a.n), a.n), bytes);
        for bad in [&bytes[1..], &bytes[..bytes.len() - 1]] {
            assert!(std::panic::catch_unwind(|| unpack(bad, a.n)).is_err());
        }
        bytes.push(0);
        assert!(std::panic::catch_unwind(|| unpack(&bytes, a.n)).is_err());
        bytes.pop();
        bytes[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(std::panic::catch_unwind(|| unpack(&bytes, a.n)).is_err());
    }
}
