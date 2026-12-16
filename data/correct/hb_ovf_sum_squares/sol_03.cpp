#include <bits/stdc++.h>
using namespace std;
int main() {
  int n;
  cin >> n;
  vector<long long> a(n);
  int i = 0;
  while (i < n) cin >> a[i++];
  long long total = 0;
  for (long long value : a) total += value * value;
  cout << total << '\n';
}
