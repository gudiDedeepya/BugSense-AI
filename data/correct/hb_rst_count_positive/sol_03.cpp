#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  long long answer = 0;
  for (int tc = 0; tc < t; ++tc) {
    answer = 0;
    int n;
    cin >> n;
    vector<int> values(n);
    for (int &value : values) cin >> value;
    for (int value : values) answer += value > 0;
    cout << answer << '\n';
  }
}
