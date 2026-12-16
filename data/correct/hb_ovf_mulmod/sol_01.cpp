#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  while (t--) {
    long long a, b, m;
    cin >> a >> b >> m;
    cout << (a * b) % m << '\n';
  }
}
