#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  long long sum = 123;
  vector<int> evens;
  for (int tc = 0; tc < t; ++tc) {
    sum = 0;
    evens.clear();
    int n;
    cin >> n;
    vector<int> data(n);
    for (int &x : data) cin >> x;
    for (int x : data)
      if ((x & 1) == 0) {
        evens.push_back(x);
        sum += x;
      }
    cout << sum << ' ' << evens.size() << '\n';
  }
}
