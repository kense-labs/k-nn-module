import std;
import nn_module from "..";
import os;
fn objective(l: const nn_module::Layer&, x: const f64[:]) -> f64 {
    var y: f64[2] = [0.0; 2]; assert(nn_module::forward(l, x, y[..]) == 0); return 2.0 * y[0] - y[1];
}
fn main() {
    var l = nn_module::Layer { .. }; var grad = nn_module::Layer { .. };
    var weights = [1.0, 2.0, 3.0, 4.0]; let bias = [0.5, -1.0]; var x = [2.0, 3.0]; var y = [0.0, 0.0]; let dy = [2.0, -1.0];
    assert(nn_module::register_parameter(2, 2, weights[..], bias[..], l) == 0); weights[0] = 77.0;
    assert(nn_module::forward(l, x[..], y[..]) == 0 && y[0] == 8.5 && y[1] == 17.0);
    var dx = [0.0, 0.0]; assert(nn_module::backward(l, x[..], dy[..], grad, dx[..]) == 0);
    let eps = 1.0e-5;
    for j in 8 {
        var a = l; var b = l; var left = x; var right = x; var expected = 0.0;
        if j < 4 { a.weights[j] += eps; b.weights[j] -= eps; expected = grad.weights[j]; }
        else if j < 6 { a.bias[j - 4] += eps; b.bias[j - 4] -= eps; expected = grad.bias[j - 4]; }
        else { left[j - 6] += eps; right[j - 6] -= eps; expected = dx[j - 6]; }
        let estimate = (objective(a, left[..]) - objective(b, right[..])) / (2.0 * eps);
        assert(abs(estimate - expected) < 1.0e-8);
    }
    var bytes = str(""); assert(nn_module::save(l, bytes) == 0);
    var tmp = str(""); assert(temp_dir(tmp)); let path = str(tmp, "/knn-", clock_ns()); defer delete_file(path);
    assert(write_file_atomic(path, bytes)); var back = str(""); assert(read_file(path, back));
    var copy = nn_module::Layer { .. }; assert(nn_module::load(back, copy) == 0 && nn_module::load(back[0..back.len - 1], copy) == 3);
    assert(nn_module::forward(copy, x[..], y[..]) == 0 && y[0] == 8.5 && y[1] == 17.0);
    assert(nn_module::module_diagnostic(nn_module::forward(copy, x[0..1], y[..])) == "invalid shape" && y[1] == 17.0);
    print("E2E OK");
}
