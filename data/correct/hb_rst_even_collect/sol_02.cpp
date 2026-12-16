#include <bits/stdc++.h>
using namespace std;
int main() {
  int t;
  cin >> t;
  vector<long long> collected;
  long long total = 0;
  while (t > 0) {
    --t;
    collected.clear();
    total = 0;
    int n;
    cin >> n;
    while (n--) {
      long long value;
      cin >> value;
      if (value % 2 == 0) collected.push_back(value);
    }
    for (size_t i = 0; i < collected.size(); ++i) total += collected[i];
    cout << total << ' ' << collected.size() << '\n';
  }
}
