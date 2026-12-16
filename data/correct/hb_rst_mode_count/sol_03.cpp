#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  vector<int> freq(1001);
  int answer = 0;
  for (int tc = 0; tc < t; ++tc) {
    fill(freq.begin(), freq.end(), 0);
    answer = 0;
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int x;
      cin >> x;
      answer = max(answer, ++freq[x]);
    }
    cout << answer << '\n';
  }
}
