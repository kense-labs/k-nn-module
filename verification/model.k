import std;
import nn_module from "..";
fn law(index: i64, expected: bool, actual: bool, post: bool) {
    print(index, " ", if expected { 1 } else { 0 }, " ", if actual { 1 } else { 0 }, " ", if post { 1 } else { 0 });
}
fn main() {
    var k = 0; var w: f64[10] = [2.0; 10]; var b: f64[4] = [1.0; 4]; var x: f64[3] = [3.0; 3];
    for m in 4 { for n in 4 { for len in 10 { for biases in 5 {
        var l = nn_module::Layer { inputs: 77, .. }; let rc = nn_module::register_parameter(m, n, w[0..len], b[0..biases], l);
        let want = m != 0 && n != 0 && n == biases && len == m * n;
        var ok = l.inputs == 77;
        if want && rc == 0 {
            var y: f64[3] = [0.0; 3]; ok = nn_module::forward(l, x[0..m], y[0..n]) == 0;
            for j in n { ok = ok && y[j] == 6 * m + 1; }
        }
        law(k, want, rc == 0, ok); k += 1;
    } } } }
}
