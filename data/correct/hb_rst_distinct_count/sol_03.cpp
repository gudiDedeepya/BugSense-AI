#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  vector<int> freq(1001);
  for (int tc = 0; tc < t; ++tc) {
    fill(freq.begin(), freq.end(), 0);
    int n;
    cin >> n;
    int seen = 0;
    while (n--) {
      int x;
      cin >> x;
      if (freq[x] == 0) ++seen;
      ++freq[x];
    }
    cout << seen << '\n';
  }
}
