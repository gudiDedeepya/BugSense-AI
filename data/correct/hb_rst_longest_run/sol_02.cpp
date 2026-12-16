#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  int longest = 0, run = 0, prior = 0;
  while (t > 0) {
    --t;
    longest = 0;
    run = 0;
    int n;
    cin >> n;
    vector<int> a(n);
    for (int &x : a) cin >> x;
    for (int i = 0; i < n; ++i) {
      if (i == 0 || a[i] != prior) run = 1;
      else ++run;
      prior = a[i];
      longest = max(longest, run);
    }
    cout << longest << '\n';
  }
}
