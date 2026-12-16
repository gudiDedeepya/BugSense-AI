#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  vector<int> even;
  long long sum = 0;
  while (t--) {
    even.clear();
    sum = 0;
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int x;
      cin >> x;
      if (x % 2 == 0) even.push_back(x);
    }
    for (int x : even) sum += x;
    cout << sum << ' ' << even.size() << '\n';
  }
}
