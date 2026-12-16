#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  while (t > 0) {
    --t;
    long long a, b, m;
    cin >> a >> b >> m;
    long long product = a * b;
    cout << product % m << '\n';
  }
}
