#include <bits/stdc++.h>
using namespace std;
int main() {
  int n;
  cin >> n;
  vector<long long> values(n);
  for (int i = 0; i < n; ++i) cin >> values[i];
  long long answer = 0;
  for (int i = 0; i < n; ++i) answer += values[i] * values[i];
  cout << answer << '\n';
}
