#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  vector<int> frequency(1001, 0);
  while (t--) {
    fill(frequency.begin(), frequency.end(), 0);
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int x;
      cin >> x;
      ++frequency[x];
    }
    int distinct = 0;
    for (int value = 1; value <= 1000; ++value)
      if (frequency[value] > 0) ++distinct;
    cout << distinct << '\n';
  }
}
