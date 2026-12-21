namespace nn_module;
import std;
import binary;
import math;
struct Layer { inputs: i64 = 0, outputs: i64 = 0, weights: f64[256] = [0.0; 256], bias: f64[16] = [0.0; 16], }
inline fn module_diagnostic(rc: i64) -> const u8[:] {
    if rc == 1 { return "invalid shape"; } if rc == 2 { return "non-finite value"; } if rc == 3 { return "bad checkpoint"; } return "ok";
}
inline fn register_parameter(inputs: i64, outputs: i64, w: const f64[:], b: const f64[:], out: Layer&) -> i64 {
    if inputs < 1 || outputs < 1 || inputs > 16 || outputs > 16 || w.len != inputs * outputs || b.len != outputs { return 1; }
    var layer = Layer { inputs: inputs, outputs: outputs, .. };
    for v, i in w { if !is_finite(v) { return 2; } layer.weights[i] = v; }
    for v, i in b { if !is_finite(v) { return 2; } layer.bias[i] = v; }
    out = layer; return 0;
}
inline fn valid(l: const Layer&) -> bool { return l.inputs > 0 && l.inputs <= 16 && l.outputs > 0 && l.outputs <= 16; }
inline fn forward(l: const Layer&, x: const f64[:], y: f64[:]) -> i64 {
    let ins = l.inputs; let outs = l.outputs;
    if !valid(l) || x.len != ins || y.len != outs { return 1; }
    var z: f64[16] = [0.0; 16];
    for i in outs {
        var acc = l.bias[i];
        let base = i * ins;
        let row = l.weights[base..base + ins];
        for j in ins { acc += x[j] * row[j]; }
        if !is_finite(acc) { return 2; }
        z[i] = acc;
    }
    for i in outs { y[i] = z[i]; } return 0;
}
inline fn backward(l: const Layer&, x: const f64[:], dy: const f64[:], grad: Layer&, dx: f64[:]) -> i64 {
    let ins = l.inputs; let outs = l.outputs;
    if !valid(l) || x.len != ins || dy.len != outs || dx.len != ins { return 1; }
    var max_x = 0.0; var max_dy = 0.0;
    for j in ins { let ax = abs(x[j]); if !is_finite(ax) { return 2; } max_x = if ax > max_x { ax } else { max_x }; }
    for i in outs { let ad = abs(dy[i]); if !is_finite(ad) { return 2; } max_dy = if ad > max_dy { ad } else { max_dy }; }
    if !is_finite(max_dy * max_x) { return 2; }
    var input: f64[16] = [0.0; 16];
    for i in outs {
        let d = dy[i]; let base = i * ins; let wrow = l.weights[base..base + ins];
        for j in ins { input[j] += d * wrow[j]; }
    }
    for j in ins { if !is_finite(input[j]) { return 2; } }
    grad.inputs = ins; grad.outputs = outs;
    for i in outs {
        let d = dy[i]; grad.bias[i] = d;
        let base = i * ins; let grow = grad.weights[base..base + ins];
        for j in ins { grow[j] = d * x[j]; }
    }
    for j in ins { dx[j] = input[j]; } return 0;
}
inline fn save(l: const Layer&, out: u8[>..]&) -> i64 {
    if !valid(l) { return 1; }
    out.append("KNN1"); out.push(l.inputs as u8); out.push(l.outputs as u8);
    for i in l.inputs * l.outputs { binary::write_f64le(out, l.weights[i]); }
    for i in l.outputs { binary::write_f64le(out, l.bias[i]); } return 0;
}
fn load(data: const u8[:], out: Layer&) -> i64 {
    if data.len < 6 || data[0..4] != "KNN1" { return 3; }
    let m: i64 = data[4]; let n: i64 = data[5];
    if m < 1 || m > 16 || n < 1 || n > 16 || data.len != 6 + 8 * (m * n + n) { return 3; }
    var params: f64[272] = [0.0; 272];
    for i in m * n + n { let v, ok = binary::read_f64le(data, 6 + i * 8); if !ok { return 3; } params[i] = v; }
    return register_parameter(m, n, params[0..m * n], params[m * n..m * n + n], out);
}
