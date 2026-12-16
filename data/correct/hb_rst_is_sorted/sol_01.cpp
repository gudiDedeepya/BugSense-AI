#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  bool sorted = true;
  while (t--) {
    sorted = true;
    int n, previous, current;
    cin >> n >> previous;
    for (int i = 1; i < n; ++i) {
      cin >> current;
      if (current < previous) sorted = false;
      previous = current;
    }
    cout << (sorted ? "YES" : "NO") << '\n';
  }
}
