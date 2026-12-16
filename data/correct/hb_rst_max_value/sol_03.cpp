#include <bits/stdc++.h>
using namespace std;
long long get_maximum(const vector<long long> &values) {
  long long answer = LLONG_MIN;
  for (size_t i = 0; i < values.size(); ++i)
    if (values[i] > answer) answer = values[i];
  return answer;
}
int main() {
  int t;
  cin >> t;
  long long best = 0;
  while (t > 0) {
    --t;
    best = LLONG_MIN;
    int n;
    cin >> n;
    vector<long long> data(n);
    for (long long &x : data) cin >> x;
    best = get_maximum(data);
    cout << best << '\n';
  }
}
