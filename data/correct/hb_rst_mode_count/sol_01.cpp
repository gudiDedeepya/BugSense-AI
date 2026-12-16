#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  vector<int> frequency(1001, 0);
  int best = 0;
  while (t--) {
    fill(frequency.begin(), frequency.end(), 0);
    best = 0;
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int x;
      cin >> x;
      ++frequency[x];
      if (frequency[x] > best) best = frequency[x];
    }
    cout << best << '\n';
  }
}
