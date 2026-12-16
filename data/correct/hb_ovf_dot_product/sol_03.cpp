#include <bits/stdc++.h>
using namespace std;
int main() {
  int n;
  cin >> n;
  long long answer = 0;
  vector<long long> first(n);
  for (long long &value : first) cin >> value;
  for (int i = 0; i < n; ++i) {
    long long value;
    cin >> value;
    answer += first[i] * value;
  }
  cout << answer << '\n';
}
