namespace nn_module;
import std;
import binary;
import math;
struct Layer { inputs: i64 = 0, outputs: i64 = 0, weights: f64[256] = [0.0; 256], bias: f64[16] = [0.0; 16], }
fn module_diagnostic(rc: i64) -> const u8[:] {
    if rc == 1 { return "invalid shape"; } if rc == 2 { return "non-finite value"; } if rc == 3 { return "bad checkpoint"; } return "ok";
}
fn register_parameter(inputs: i64, outputs: i64, w: const f64[:], b: const f64[:], out: Layer&) -> i64 {
    if inputs < 1 || outputs < 1 || inputs > 16 || outputs > 16 || w.len != inputs * outputs || b.len != outputs { return 1; }
    var layer = Layer { inputs: inputs, outputs: outputs, .. };
    for v, i in w { if !is_finite(v) { return 2; } layer.weights[i] = v; }
    for v, i in b { if !is_finite(v) { return 2; } layer.bias[i] = v; }
    out = layer; return 0;
}
fn valid(l: const Layer&) -> bool { return l.inputs > 0 && l.inputs <= 16 && l.outputs > 0 && l.outputs <= 16; }
fn forward(l: const Layer&, x: const f64[:], y: f64[:]) -> i64 {
    if !valid(l) || x.len != l.inputs || y.len != l.outputs { return 1; }
    var z = l.bias;
    for i in l.outputs { for j in l.inputs { z[i] += x[j] * l.weights[i * l.inputs + j]; }
        if !is_finite(z[i]) { return 2; } }
    for i in y.len { y[i] = z[i]; } return 0;
}
fn backward(l: const Layer&, x: const f64[:], dy: const f64[:], grad: Layer&, dx: f64[:]) -> i64 {
    if !valid(l) || x.len != l.inputs || dy.len != l.outputs || dx.len != l.inputs { return 1; }
    var g = Layer { inputs: l.inputs, outputs: l.outputs, .. }; var input: f64[16] = [0.0; 16];
    for i in l.outputs { g.bias[i] = dy[i]; for j in l.inputs {
        let at = i * l.inputs + j; g.weights[at] = dy[i] * x[j]; input[j] += dy[i] * l.weights[at];
        if !is_finite(g.weights[at]) || !is_finite(input[j]) { return 2; }
    } }
    grad = g; for j in l.inputs { dx[j] = input[j]; } return 0;
}
fn save(l: const Layer&, out: u8[>..]&) -> i64 {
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
