#include <bits/stdc++.h>
using namespace std;
int main() {
  int n;
  cin >> n;
  vector<long long> a(n), b(n);
  for (int i = 0; i < n; ++i) cin >> a[i];
  for (int i = 0; i < n; ++i) cin >> b[i];
  long long dot = 0;
  for (int i = 0; i < n; ++i) dot += a[i] * b[i];
  cout << dot << '\n';
}
