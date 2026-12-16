#include <bits/stdc++.h>
using namespace std;
int main() {
  int n;
  cin >> n;
  priority_queue<long long> top;
  for (int i = 0; i < n; ++i) {
    long long value;
    cin >> value;
    top.push(value);
  }
  long long first = top.top();
  top.pop();
  cout << first + top.top() << '\n';
}
