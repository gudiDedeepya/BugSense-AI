#include <bits/stdc++.h>
using namespace std;
int main() {
  int n;
  cin >> n;
  vector<pair<long long, long long>> rectangles(n);
  for (int i = 0; i < n; ++i) cin >> rectangles[i].first >> rectangles[i].second;
  long long total = 0;
  for (int i = 0; i < n; ++i) total += rectangles[i].first * rectangles[i].second;
  cout << total << '\n';
}
