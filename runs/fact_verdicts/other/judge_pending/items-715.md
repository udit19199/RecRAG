Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 4 items.

=== ITEM id=6192e2f75f4ab462 ===
Gold sentences and facts:
Sentence 0: No . Name ( birth -- death ) Portrait Party Term of office Electorate served Elections won Ministry Ref Sir Edmund Barton ( 1849 -- 1920 ) Protectionist 1 January 1901 24 September 1903 Hunter , NSW , 1901 -- 1903 ( resigned ) 1901 Barton Alfred Deakin ( 1856 -- 1919 ) Protectionist 24 September 1903 27 April 1904 Ballaarat , Vic , 1901 -- 1913 ( retired ) 1903 1st Deakin Chris Watson ( 1867 -- 1941 ) Labour 27 April 1904 18 August 1904 Bland , NSW , 1901 -- 1906 South Sydney , NSW , 1906 -- 1910 ( retired ) -- Watson George Reid ( 1845 -- 1918 ) Free Trade 18 August 1904 5 July 1905 East Sydney , NSW , 1901 -- 1909 ( resigned ) -- Reid ( 2 ) Alfred Deakin ( 1856 -- 1919 ) Protectionist 5 July 1905 13 November 1908 Ballaarat , Vic , 1901 -- 1913 ( retired ) -- 2nd Deakin 1906 3rd Deakin 5 Andrew Fisher ( 1862 -- 1928 ) Labour 13 November 1908 2 June 1909 Wide Bay , Qld , 1901 -- 1915 ( resigned ) -- 1st Fisher ( 2 ) Alfred Deakin ( 1856 -- 1919 ) Commonwealth Liberal 2 June 1909 29 April 1910 Ballaarat , Vic , 1901 -- 1913 ( retired ) -- 4th Deakin ( 5 ) Andrew Fisher ( 1862 -- 1928 ) Labor 29 April 1910 24 June 1913 Wide Bay , Qld , 1901 -- 1915 ( resigned ) 1910 2nd Fisher 6 Joseph Cook ( 1860 -- 1947 ) Commonwealth Liberal 24 June 1913 17 September 1914 Parramatta , NSW , 1901 -- 1921 ( resigned ) 1913 Cook ( 5 ) Andrew Fisher ( 1862 -- 1928 ) Labor 17 September 1914 27 October 1915 Wide Bay , Qld , 1901 -- 1915 ( resigned ) 1914 3rd Fisher Billy Hughes ( 1862 -- 1952 ) Labor 27 October 1915 14 November 1916 West Sydney , NSW , 1901 -- 1917 Bendigo , Vic , 1917 -- 1922 North Sydney , NSW , 1922 -- 1949 Bradfield , NSW , 1949 -- 1952 ( died ) -- 1st Hughes 7 National Labor 14 November 1916 17 February 1917 -- 2nd Hughes Nationalist 17 February 1917 9 February 1923 -- 3rd Hughes 1917 4th Hughes 1919 5th Hughes 8 Stanley Bruce ( 1883 -- 1967 ) Nationalist ( Coalition ) 9 February 1923 22 October 1929 Flinders , Vic , 1918 -- 1929 ( defeated ) ; 1931 -- 1933 ( resigned ) 1922 1st Bruce 1925 2nd Bruce 1928 3rd Bruce 9 James Scullin ( 1876 -- 1953 ) Labor 22 October 1929 6 January 1932 Corangamite , Vic , 1910 -- 1913 ( defeated ) Yarra , Vic , 1922 -- 1949 ( retired ) 1929 Scullin 10 Joseph Lyons ( 1879 -- 1939 ) United Australia ( Coalition ) 6 January 1932 7 April 1939 † Wilmot , Tas , 1929 -- 1939 ( died ) 1931 1st Lyons 1934 2nd Lyons -- 3rd Lyons 1937 4th Lyons 11 Sir Earle Page ( 1880 -- 1961 ) Country ( Coalition ) 7 April 1939 26 April 1939 Cowper , NSW 1919 -- 1961 ( defeated ) -- Page 12 Robert Menzies ( 1894 -- 1978 ) United Australia ( Coalition ) 26 April 1939 28 August 1941 Kooyong , Vic , 1934 -- 1966 ( resigned ) -- 1st Menzies 2nd Menzies 1940 3rd Menzies 13 Arthur Fadden ( 1894 -- 1973 ) Country ( Coalition ) 28 August 1941 7 October 1941 Darling Downs , Qld 1936 -- 1949 McPherson , Qld 1949 -- 1958 ( retired ) -- Fadden 14 John Curtin ( 1885 -- 1945 ) Labor 7 October 1941 5 July 1945 † Fremantle , WA , 1928 -- 1931 ( defeated ) ; 1934 -- 1945 ( died ) -- 1st Curtin 1943 2nd Curtin 15 Frank Forde ( 1890 -- 1983 ) Labor 6 July 1945 13 July 1945 Capricornia , Qld , 1922 -- 1946 ( defeated ) -- Forde 16 Ben Chifley ( 1885 -- 1951 ) Labor 13 July 1945 19 December 1949 Macquarie , NSW , 1928 -- 1931 ( defeated ) ; 1940 -- 1951 ( died ) -- 1st Chifley 1946 2nd Chifley ( 12 ) Sir Robert Menzies ( 1894 -- 1978 ) Liberal ( Coalition ) 19 December 1949 26 January 1966 Kooyong , Vic , 1934 -- 1966 ( resigned ) 1949 4th Menzies 1951 5th Menzies 1954 6th Menzies 1955 7th Menzies 1958 8th Menzies 1961 9th Menzies 1963 10th Menzies 17 Harold Holt ( 1908 -- 1967 ) Liberal ( Coalition ) 26 January 1966 19 December 1967 † Fawkner , Vic , 1935 -- 1949 Higgins , Vic , 1949 -- 1967 ( disappeared ) -- 1st Holt 1966 2nd Holt 18 John McEwen ( 1900 -- 1980 ) Country ( Coalition ) 19 December 1967 10 January 1968 Echuca , Vic , 1934 -- 1937 Indi , Vic , 1937 -- 1949 Murray , Vic , 1949 -- 1971 ( resigned ) -- McEwen 19 John Gorton ( 1911 -- 2002 ) Liberal ( Coalition ) 10 January 1968 10 March 1971 Senator 1950 -- 1968 ( resigned ) MP for Higgins , Vic , 1968 -- 1975 ( retired ) -- 1st Gorton 1969 2nd Gorton 20 William McMahon ( 1908 -- 1988 ) Liberal ( Coalition ) 10 March 1971 5 December 1972 Lowe , NSW , 1949 -- 1982 ( resigned ) -- McMahon 21 Gough Whitlam ( 1916 -- 2014 ) Labor 5 December 1972 11 November Werriwa , NSW , 1952 -- 1978 ( resigned ) 1972 1st Whitlam -- 2nd Whitlam 3rd Whitlam 22 Malcolm Fraser ( 1930 -- 2015 ) Liberal ( Coalition ) 11 November 11 March Wannon , Vic , 1955 -- 1983 ( resigned ) -- 1st Fraser 2nd Fraser 1977 3rd Fraser 1980 4th Fraser 23 Bob Hawke ( 1929 -- ) Labor 11 March 20 December 1991 Wills , Vic , 1980 -- 1992 ( resigned ) 1st Hawke 1984 2nd Hawke 3rd Hawke 1990 4th Hawke 24 Paul Keating ( 1944 -- ) Labor 20 December 1991 11 March Blaxland , NSW , 1969 -- 1996 ( resigned ) -- 1st Keating 1993 2nd Keating 25 John Howard ( 1939 -- ) Liberal ( Coalition ) 11 March 3 December 2007 Bennelong , NSW , 1974 -- 2007 ( defeated ) 1st Howard 1998 2nd Howard 2001 3rd Howard 4th Howard 26 Kevin Rudd ( 1957 -- ) Labor 3 December 2007 24 June Griffith , Qld , 1998 -- 2013 ( resigned ) 2007 1st Rudd 27 Julia Gillard ( 1961 -- ) Labor 24 June 27 June 2013 Lalor , Vic , 1998 -- 2013 ( retired ) -- 1st Gillard 2nd Gillard ( 26 ) Kevin Rudd ( 1957 -- ) Labor 27 June 2013 18 September 2013 Griffith , Qld , 1998 -- 2013 ( resigned ) -- 2nd Rudd 28 Tony Abbott ( 1957 -- ) Liberal ( Coalition ) 18 September 2013 15 September 2015 Warringah , NSW , since 1994 2013 Abbott 29 Malcolm Turnbull ( 1954 -- ) Liberal ( Coalition ) 15 September 2015 Incumbent Wentworth , NSW , since 2004 -- 1st Turnbull 2016 2nd Turnbull
  Fact 0.0: Sir Edmund Barton (1849 to 1920) was Prime Minister from 1 January 1901 to 24 September 1903.
  Fact 0.1: Edmund Barton was a Protectionist.
  Fact 0.2: Edmund Barton represented Hunter, NSW, from 1901 to 1903 and resigned.
  Fact 0.3: Edmund Barton won the 1901 election.
  Fact 0.4: Edmund Barton led the Barton ministry.
  Fact 0.5: Alfred Deakin (1856 to 1919) was Prime Minister from 24 September 1903 to 27 April 1904.
  Fact 0.6: Alfred Deakin was a Protectionist.
  Fact 0.7: Alfred Deakin represented Ballaarat, Vic, from 1901 to 1913 and retired.
  Fact 0.8: Alfred Deakin won the 1903 election.
  Fact 0.9: Alfred Deakin led the 1st Deakin ministry.
  Fact 0.10: Chris Watson (1867 to 1941) was Prime Minister from 27 April 1904 to 18 August 1904.
  Fact 0.11: Chris Watson was a Labour member.
  Fact 0.12: Chris Watson represented Bland, NSW, from 1901 to 1906.
  Fact 0.13: Chris Watson represented South Sydney, NSW, from 1906 to 1910 and retired.
  Fact 0.14: Chris Watson led the Watson ministry.
  Fact 0.15: George Reid (1845 to 1918) was Prime Minister from 18 August 1904 to 5 July 1905.
  Fact 0.16: George Reid was a Free Trade member.
  Fact 0.17: George Reid represented East Sydney, NSW, from 1901 to 1909 and resigned.
  Fact 0.18: George Reid led the Reid ministry.
  Fact 0.19: Alfred Deakin was Prime Minister again from 5 July 1905 to 13 November 1908.
  Fact 0.20: Alfred Deakin was a Protectionist in this term.
  Fact 0.21: Alfred Deakin led the 2nd Deakin ministry.
  Fact 0.22: Alfred Deakin won the 1906 election.
  Fact 0.23: Alfred Deakin led the 3rd Deakin ministry after the 1906 election.
  Fact 0.24: Andrew Fisher (1862 to 1928) was Prime Minister from 13 November 1908 to 2 June 1909.
  Fact 0.25: Andrew Fisher was a Labour member.
  Fact 0.26: Andrew Fisher represented Wide Bay, Qld, from 1901 to 1915 and resigned.
  Fact 0.27: Andrew Fisher led the 1st Fisher ministry.
  Fact 0.28: Alfred Deakin was Prime Minister from 2 June 1909 to 29 April 1910.
  Fact 0.29: Alfred Deakin was a Commonwealth Liberal in this term.
  Fact 0.30: Alfred Deakin led the 4th Deakin ministry.
  Fact 0.31: Andrew Fisher was Prime Minister from 29 April 1910 to 24 June 1913.
  Fact 0.32: Andrew Fisher was a Labor member in this term.
  Fact 0.33: Andrew Fisher won the 1910 election.
  Fact 0.34: Andrew Fisher led the 2nd Fisher ministry.
  Fact 0.35: Joseph Cook (1860 to 1947) was Prime Minister from 24 June 1913 to 17 September 1914.
  Fact 0.36: Joseph Cook was a Commonwealth Liberal.
  Fact 0.37: Joseph Cook represented Parramatta, NSW, from 1901 to 1921 and resigned.
  Fact 0.38: Joseph Cook won the 1913 election.
  Fact 0.39: Joseph Cook led the Cook ministry.
  Fact 0.40: Andrew Fisher was Prime Minister from 17 September 1914 to 27 October 1915.
  Fact 0.41: Andrew Fisher was a Labor member in this term.
  Fact 0.42: Andrew Fisher won the 1914 election.
  Fact 0.43: Andrew Fisher led the 3rd Fisher ministry.
  Fact 0.44: Billy Hughes (1862 to 1952) was Prime Minister from 27 October 1915 to 14 November 1916.
  Fact 0.45: Billy Hughes was a Labor member.
  Fact 0.46: Billy Hughes represented West Sydney, NSW, from 1901 to 1917.
  Fact 0.47: Billy Hughes represented Bendigo, Vic, from 1917 to 1922.
  Fact 0.48: Billy Hughes represented North Sydney, NSW, from 1922 to 1949.
  Fact 0.49: Billy Hughes represented Bradfield, NSW, from 1949 to 1952, ending with his death.
  Fact 0.50: Billy Hughes led the 1st Hughes ministry.
  Fact 0.51: Billy Hughes was Prime Minister from 14 November 1916 to 17 February 1917 as a National Labor member.
  Fact 0.52: Billy Hughes led the 2nd Hughes ministry.
  Fact 0.53: Billy Hughes was Prime Minister from 17 February 1917 to 9 February 1923 as a Nationalist.
  Fact 0.54: Billy Hughes led the 3rd Hughes ministry.
  Fact 0.55: Billy Hughes won the 1917 election and led the 4th Hughes ministry.
  Fact 0.56: Billy Hughes won the 1919 election and led the 5th Hughes ministry.
  Fact 0.57: Stanley Bruce (1883 to 1967) was Prime Minister from 9 February 1923 to 22 October 1929.
  Fact 0.58: Stanley Bruce was a Nationalist (Coalition) member.
  Fact 0.59: Stanley Bruce represented Flinders, Vic, from 1918 to 1929 and was defeated.
  Fact 0.60: Stanley Bruce represented Flinders, Vic, from 1931 to 1933 and resigned.
  Fact 0.61: Stanley Bruce won the 1922 election and led the 1st Bruce ministry.
  Fact 0.62: Stanley Bruce won the 1925 election and led the 2nd Bruce ministry.
  Fact 0.63: Stanley Bruce won the 1928 election and led the 3rd Bruce ministry.
  Fact 0.64: James Scullin (1876 to 1953) was Prime Minister from 22 October 1929 to 6 January 1932.
  Fact 0.65: James Scullin was a Labor member.
  Fact 0.66: James Scullin represented Corangamite, Vic, from 1910 to 1913 and was defeated.
  Fact 0.67: James Scullin represented Yarra, Vic, from 1922 to 1949 and retired.
  Fact 0.68: James Scullin won the 1929 election and led the Scullin ministry.
  Fact 0.69: Joseph Lyons (1879 to 1939) was Prime Minister from 6 January 1932 to 7 April 1939.
  Fact 0.70: Joseph Lyons was a United Australia (Coalition) member.
  Fact 0.71: Joseph Lyons represented Wilmot, Tas, from 1929 to 1939 and died in office.
  Fact 0.72: Joseph Lyons won the 1931 election and led the 1st Lyons ministry.
  Fact 0.73: Joseph Lyons won the 1934 election and led the 2nd Lyons ministry.
  Fact 0.74: Joseph Lyons led the 3rd Lyons ministry.
  Fact 0.75: Joseph Lyons won the 1937 election and led the 4th Lyons ministry.
  Fact 0.76: Sir Earle Page (1880 to 1961) was Prime Minister from 7 April 1939 to 26 April 1939.
  Fact 0.77: Earle Page was a Country (Coalition) member.
  Fact 0.78: Earle Page represented Cowper, NSW, from 1919 to 1961 and was defeated.
  Fact 0.79: Earle Page led the Page ministry.
  Fact 0.80: Robert Menzies (1894 to 1978) was Prime Minister from 26 April 1939 to 28 August 1941.
  Fact 0.81: Robert Menzies was a United Australia (Coalition) member.
  Fact 0.82: Robert Menzies represented Kooyong, Vic, from 1934 to 1966 and resigned.
  Fact 0.83: Robert Menzies led the 1st Menzies ministry.
  Fact 0.84: Robert Menzies led the 2nd Menzies ministry.
  Fact 0.85: Robert Menzies won the 1940 election and led the 3rd Menzies ministry.
  Fact 0.86: Arthur Fadden (1894 to 1973) was Prime Minister from 28 August 1941 to 7 October 1941.
  Fact 0.87: Arthur Fadden was a Country (Coalition) member.
  Fact 0.88: Arthur Fadden represented Darling Downs, Qld, from 1936 to 1949.
  Fact 0.89: Arthur Fadden represented McPherson, Qld, from 1949 to 1958 and retired.
  Fact 0.90: Arthur Fadden led the Fadden ministry.
  Fact 0.91: John Curtin (1885 to 1945) was Prime Minister from 7 October 1941 to 5 July 1945.
  Fact 0.92: John Curtin was a Labor member.
  Fact 0.93: John Curtin represented Fremantle, WA, from 1928 to 1931 and was defeated.
  Fact 0.94: John Curtin represented Fremantle, WA, from 1934 to 1945 and died in office.
  Fact 0.95: John Curtin led the 1st Curtin ministry.
  Fact 0.96: John Curtin won the 1943 election and led the 2nd Curtin ministry.
  Fact 0.97: Frank Forde (1890 to 1983) was Prime Minister from 6 July 1945 to 13 July 1945.
  Fact 0.98: Frank Forde was a Labor member.
  Fact 0.99: Frank Forde represented Capricornia, Qld, from 1922 to 1946 and was defeated.
  Fact 0.100: Frank Forde led the Forde ministry.
  Fact 0.101: Ben Chifley (1885 to 1951) was Prime Minister from 13 July 1945 to 19 December 1949.
  Fact 0.102: Ben Chifley was a Labor member.
  Fact 0.103: Ben Chifley represented Macquarie, NSW, from 1928 to 1931 and was defeated.
  Fact 0.104: Ben Chifley represented Macquarie, NSW, from 1940 to 1951 and died in office.
  Fact 0.105: Ben Chifley led the 1st Chifley ministry.
  Fact 0.106: Ben Chifley won the 1946 election and led the 2nd Chifley ministry.
  Fact 0.107: Sir Robert Menzies (1894 to 1978) was Prime Minister from 19 December 1949 to 26 January 1966.
  Fact 0.108: Robert Menzies was a Liberal (Coalition) member in this term.
  Fact 0.109: Robert Menzies represented Kooyong, Vic, from 1934 to 1966 and resigned.
  Fact 0.110: Robert Menzies won elections in 1949, 1951, 1954, 1955, 1958, 1961 and 1963.
  Fact 0.111: Robert Menzies led the 4th through 10th Menzies ministries.
  Fact 0.112: Harold Holt (1908 to 1967) was Prime Minister from 26 January 1966 to 19 December 1967 and disappeared in office.
  Fact 0.113: Harold Holt was a Liberal (Coalition) member.
  Fact 0.114: Harold Holt represented Fawkner, Vic, from 1935 to 1949.
  Fact 0.115: Harold Holt represented Higgins, Vic, from 1949 to 1967, ending when he disappeared.
  Fact 0.116: Harold Holt led the 1st Holt ministry.
  Fact 0.117: Harold Holt won the 1966 election and led the 2nd Holt ministry.
  Fact 0.118: John McEwen (1900 to 1980) was Prime Minister from 19 December 1967 to 10 January 1968.
  Fact 0.119: John McEwen was a Country (Coalition) member.
  Fact 0.120: John McEwen represented Echuca, Vic, from 1934 to 1937.
  Fact 0.121: John McEwen represented Indi, Vic, from 1937 to 1949.
  Fact 0.122: John McEwen represented Murray, Vic, from 1949 to 1971 and resigned.
  Fact 0.123: John McEwen led the McEwen ministry.
  Fact 0.124: John Gorton (1911 to 2002) was Prime Minister from 10 January 1968 to 10 March 1971.
  Fact 0.125: John Gorton was a Liberal (Coalition) member.
  Fact 0.126: John Gorton was a Senator from 1950 to 1968 and resigned.
  Fact 0.127: John Gorton was MP for Higgins, Vic, from 1968 to 1975 and retired.
  Fact 0.128: John Gorton led the 1st Gorton ministry.
  Fact 0.129: John Gorton won the 1969 election and led the 2nd Gorton ministry.
  Fact 0.130: William McMahon (1908 to 1988) was Prime Minister from 10 March 1971 to 5 December 1972.
  Fact 0.131: William McMahon was a Liberal (Coalition) member.
  Fact 0.132: William McMahon represented Lowe, NSW, from 1949 to 1982 and resigned.
  Fact 0.133: William McMahon led the McMahon ministry.
  Fact 0.134: Gough Whitlam (1916 to 2014) was Prime Minister from 5 December 1972 to 11 November.
  Fact 0.135: Gough Whitlam was a Labor member.
  Fact 0.136: Gough Whitlam represented Werriwa, NSW, from 1952 to 1978 and resigned.
  Fact 0.137: Gough Whitlam won the 1972 election and led the 1st Whitlam ministry.
  Fact 0.138: Gough Whitlam led the 2nd Whitlam ministry.
  Fact 0.139: Gough Whitlam led the 3rd Whitlam ministry.
  Fact 0.140: Malcolm Fraser (1930 to 2015) was Prime Minister from 11 November to 11 March.
  Fact 0.141: Malcolm Fraser was a Liberal (Coalition) member.
  Fact 0.142: Malcolm Fraser represented Wannon, Vic, from 1955 to 1983 and resigned.
  Fact 0.143: Malcolm Fraser led the 1st Fraser ministry.
  Fact 0.144: Malcolm Fraser led the 2nd Fraser ministry.
  Fact 0.145: Malcolm Fraser won the 1977 election and led the 3rd Fraser ministry.
  Fact 0.146: Malcolm Fraser won the 1980 election and led the 4th Fraser ministry.
  Fact 0.147: Bob Hawke (born 1929) was Prime Minister from 11 March to 20 December 1991.
  Fact 0.148: Bob Hawke was a Labor member.
  Fact 0.149: Bob Hawke represented Wills, Vic, from 1980 to 1992 and resigned.
  Fact 0.150: Bob Hawke led the 1st Hawke ministry.
  Fact 0.151: Bob Hawke won the 1984 election and led the 2nd Hawke ministry.
  Fact 0.152: Bob Hawke led the 3rd Hawke ministry.
  Fact 0.153: Bob Hawke won the 1990 election and led the 4th Hawke ministry.
  Fact 0.154: Paul Keating (born 1944) was Prime Minister from 20 December 1991 to 11 March.
  Fact 0.155: Paul Keating was a Labor member.
  Fact 0.156: Paul Keating represented Blaxland, NSW, from 1969 to 1996 and resigned.
  Fact 0.157: Paul Keating led the 1st Keating ministry.
  Fact 0.158: Paul Keating won the 1993 election and led the 2nd Keating ministry.
  Fact 0.159: John Howard (born 1939) was Prime Minister from 11 March to 3 December 2007.
  Fact 0.160: John Howard was a Liberal (Coalition) member.
  Fact 0.161: John Howard represented Bennelong, NSW, from 1974 to 2007 and was defeated.
  Fact 0.162: John Howard led the 1st Howard ministry.
  Fact 0.163: John Howard won the 1998 election and led the 2nd Howard ministry.
  Fact 0.164: John Howard won the 2001 election and led the 3rd Howard ministry.
  Fact 0.165: John Howard led the 4th Howard ministry.
  Fact 0.166: Kevin Rudd (born 1957) was Prime Minister from 3 December 2007 to 24 June.
  Fact 0.167: Kevin Rudd was a Labor member.
  Fact 0.168: Kevin Rudd represented Griffith, Qld, from 1998 to 2013 and resigned.
  Fact 0.169: Kevin Rudd won the 2007 election and led the 1st Rudd ministry.
  Fact 0.170: Julia Gillard (born 1961) was Prime Minister from 24 June to 27 June 2013.
  Fact 0.171: Julia Gillard was a Labor member.
  Fact 0.172: Julia Gillard represented Lalor, Vic, from 1998 to 2013 and retired.
  Fact 0.173: Julia Gillard led the 1st Gillard ministry.
  Fact 0.174: Julia Gillard led the 2nd Gillard ministry.
  Fact 0.175: Kevin Rudd was Prime Minister again from 27 June 2013 to 18 September 2013.
  Fact 0.176: Kevin Rudd was a Labor member.
  Fact 0.177: Kevin Rudd represented Griffith, Qld, from 1998 to 2013 and resigned.
  Fact 0.178: Kevin Rudd led the 2nd Rudd ministry.
  Fact 0.179: Tony Abbott (born 1957) was Prime Minister from 18 September 2013 to 15 September 2015.
  Fact 0.180: Tony Abbott was a Liberal (Coalition) member.
  Fact 0.181: Tony Abbott has represented Warringah, NSW, since 1994.
  Fact 0.182: Tony Abbott won the 2013 election and led the Abbott ministry.
  Fact 0.183: Malcolm Turnbull (born 1954) has been Prime Minister since 15 September 2015.
  Fact 0.184: Malcolm Turnbull is a Liberal (Coalition) member.
  Fact 0.185: Malcolm Turnbull has represented Wentworth, NSW, since 2004.
  Fact 0.186: Malcolm Turnbull led the 1st Turnbull ministry.
  Fact 0.187: Malcolm Turnbull won the 2016 election and led the 2nd Turnbull ministry.
  Fact 0.188: Malcolm Turnbull is still in office.
Sentence 1: Federation occurred on 1 January 1901 , but elections for the first parliament were not scheduled until late March . In the interim , an unelected caretaker government was necessary . In what is now known as the Hopetoun Blunder , the governor - general , Lord Hopetoun , invited Sir William Lyne , the premier of the most populous state , New South Wales , to form a government . Lyne was unable to do so and returned his commission in favour of Edmund Barton , who became the first Prime Minister and led the inaugural government into and beyond the election .
  Fact 1.0: Federation occurred on 1 January 1901.
  Fact 1.1: Elections for the first parliament were not scheduled until late March.
  Fact 1.2: In the interim, an unelected caretaker government was necessary.
  Fact 1.3: The event is now known as the Hopetoun Blunder.
  Fact 1.4: The governor-general, Lord Hopetoun, invited Sir William Lyne to form a government.
  Fact 1.5: Sir William Lyne was the premier of New South Wales.
  Fact 1.6: New South Wales was the most populous state.
  Fact 1.7: Sir William Lyne was unable to form a government.
  Fact 1.8: Sir William Lyne returned his commission in favour of Edmund Barton.
  Fact 1.9: Edmund Barton became the first Prime Minister.
  Fact 1.10: Edmund Barton led the inaugural government into the election.
  Fact 1.11: Edmund Barton led the inaugural government beyond the election.

Retrieved items:
<item 1>
Prime Minister of Australia
NSW , since 1994 2013 Abbott 29 Malcolm Turnbull ( 1954 -- ) Liberal ( Coalition ) 15 September 2015 Incumbent Wentworth , NSW , since 2004 -- 1st Turnbull 2016
2nd Turnbull See also ( edit ) Deputy Prime Minister of Australia List of Prime Ministers of Australia List of Prime Ministers of Australia by age List of Prime
Ministers of Australia by time in office List of Prime Ministers of Australia ( graphical ) Historical rankings of Prime Ministers of Australia Prime Ministers
Avenue in Horse Chestnut Avenue in the Ballarat Botanical Gardens contains a collection of bronze busts of former Australian Prime Ministers . Spouse of the
Prime Minister of Australia Transportation of the Prime Minister of Australia List of Australian Leaders of the Opposition Prime Ministers of Queen Elizabeth II
List of Commonwealth Heads of Government List of Privy Counsellors ( 1952 -- present ) Prime Minister 's XI Notes ( edit ) ^ Jump up to : The Electoral Division
of Ballaarat was spelled with a double a until 1977 .
</item 1>

<item 2>
Prime Minister of Australia
Fisher Cook Fisher Hughes Bruce Scullin Lyons Page Menzies Fadden Curtin Forde Chifley Menzies Holt McEwen Gorton McMahon Whitlam Fraser Hawke Keating Howard
Rudd Gillard Rudd Abbott Turnbull Lists of Prime Ministers of Australia By order Order of service Service ( graphical ) Statehood Historical rankings Military
service Time in office Age By professional life Political affiliation Spouses Prime Minister 's spouse Parliament of Australia Components Queen ( represented by
the Governor - General ) Senate House of Representatives Parliamentary officers Senate President of the Senate Clerk Leader of the Government in the Senate
Manager of Government Business Leader of the Opposition in the Senate Manager of Opposition Business Whips ( list ) House of Representatives Speaker of the
Australian House of Representatives Clerk Prime Minister Leader of the House Leader of the Opposition Manager of Opposition Business Whips ( list ) Members
Served in both houses Represented multiple states 30 + years Father of the Parliament Senate Current ( previous ) Appointees Women Father of the Senate House of
Representatives Current ( previous ) Women Father of the House Parliaments Chronology of Australian federal parliaments 44th 45th Parliament of Australia
Procedure Speech from the throne Joint meetings Question time Matter of public importance Readings of bills Queen 's Consent Royal
</item 2>

<item 3>
Prime Minister of Australia
The formal title of the portfolio has always been simply `` Prime Minister '' , except for the period of the Fourth Deakin Ministry ( June 1909 to April 1910 )
, when it was known as `` Prime Minister ( without portfolio ) '' . If a government can not get its appropriation ( budget ) legislation passed by the House of
Representatives , or the House passes a vote of `` no confidence '' in the government , the Prime Minister is bound by convention to immediately advise the
Governor - General to dissolve the House of Representatives and hold a fresh election . Following a resignation in other circumstances , or the death of a Prime
Minister , the governor - general will generally appoint as Prime Minister the person elected as leader by the governing party or , in the case of a coalition ,
the senior party in the coalition . There have been four notable exceptions to this : When Joseph Lyons , Prime Minister and leader of the United Australia
Party ( UAP ) , died suddenly in April 1939 , the governor - general , Lord Gowrie , called on Sir Earle Page to become caretaker Prime Minister . Page was the
leader of the smaller party in the governing coalition , the Country Party .
</item 3>

<item 4>
Prime Minister of Australia
NSW , 1949 -- 1982 ( resigned ) -- McMahon 21 Gough Whitlam ( 1916 -- 2014 ) Labor 5 December 1972 11 November Werriwa , NSW , 1952 -- 1978 ( resigned ) 1972
1st Whitlam -- 2nd Whitlam 3rd Whitlam 22 Malcolm Fraser ( 1930 -- 2015 ) Liberal ( Coalition ) 11 November 11 March Wannon , Vic , 1955 -- 1983 ( resigned ) --
1st Fraser 2nd Fraser 1977 3rd Fraser 1980 4th Fraser 23 Bob Hawke ( 1929 -- ) Labor 11 March 20 December 1991 Wills , Vic , 1980 -- 1992 ( resigned ) 1st Hawke
1984 2nd Hawke 3rd Hawke 1990 4th Hawke 24 Paul Keating ( 1944 -- ) Labor 20 December 1991 11 March Blaxland , NSW ,
</item 4>

<item 5>
Prime Minister of Australia
Fraser accepted these terms and immediately advised a double dissolution . An election was called for 13 December , which the Liberal Party won in its own right
( although the Liberals governed in a coalition with the Country Party ) . Powers and role ( edit ) The first Prime Minister of Australia , Edmund Barton (
sitting second from left ) , with his Cabinet , 1901 . Most of the Prime Minister 's powers derive from being head of Government . In practice , the Federal
Executive Council will act to ratify all decisions made by the cabinet and decisions of the cabinet will always require the support of the Prime Minister . The
powers of the governor - general to grant Royal Assent to legislation , to dissolve and prorogue parliament , to call elections and to make appointments are
exercised on the advice of the Prime Minister .
</item 5>

<item 6>
Prime Minister of Australia
The three youngest people when they first became Prime Minister were : Chris Watson -- 37 Stanley Bruce -- 39 Robert Menzies -- 44 The three oldest people when
they first became Prime Minister were : John McEwen -- 67 William McMahon -- 63 Malcolm Turnbull -- 60 The three youngest people to last leave the office of
Prime Minister were : Chris Watson -- 37 Arthur Fadden -- 46 years 5 months 22 days Stanley Bruce -- 46 years 6 months 7 days The three oldest people to last
leave the office of Prime Minister were : Robert Menzies -- 71 John Howard -- 68 John McEwen -- 67 List and timeline ( edit ) Main article : List of Prime
Ministers of Australia The longest - serving Prime Minister was Sir Robert Menzies , who served in office twice : from 26 April 1939 to 28 August 1941 , and
again from 19 December 1949 to 26 January 1966 . In total Robert Menzies spent 18 years , 5 months and 12 days in office . He served under the United Australia
Party and the Liberal Party respectively .
</item 6>

<item 7>
Prime Minister of Australia
NSW , 1928 -- 1931 ( defeated ) ; 1940 -- 1951 ( died ) -- 1st Chifley 1946 2nd Chifley ( 12 ) Sir Robert Menzies ( 1894 -- 1978 ) Liberal ( Coalition ) 19
December 1949 26 January 1966 Kooyong , Vic , 1934 -- 1966 ( resigned ) 1949 4th Menzies 1951 5th Menzies 1954 6th Menzies 1955 7th Menzies 1958 8th Menzies
1961 9th Menzies 1963 10th Menzies 17 Harold Holt ( 1908 -- 1967 ) Liberal ( Coalition ) 26 January 1966 19 December 1967 † Fawkner , Vic , 1935 -- 1949 Higgins
, Vic ,
</item 7>

<item 8>
Prime Minister of Australia
and Administrators Premiers and Chief Ministers Parliaments and Assemblies State courts State electoral systems Local government ( show ) NSW Vic Qld WA SA Tas
NT Related topics ( show ) Regions Foreign relations Defence Force Public holidays Republicanism Other countries Atlas Australia 's first Prime Minister ,
Edmund Barton at the central table in the House of Representatives in 1901 . The Prime Minister of Australia is appointed by the Governor - General of Australia
under Section 64 of the Australian Constitution , which empowers the Governor - General , as the official representative of the monarch , to appoint government
ministers of state and requires them to be members of the House of Representatives or the Senate , or become members within three months of the appointment .
The Prime Minister and Treasurer are traditionally members of the House , but the Constitution does not have such a requirement . Before being sworn in as a
Minister of the Crown , a person must first be sworn in as a member of the Federal Executive Council if they are not already a member . Membership of the
Federal Executive Council entitles the member to the style of The Honourable ( usually abbreviated to The Hon ) for life , barring exceptional circumstances .
The senior members of the Executive Council constitute the Cabinet of Australia .
</item 8>

<item 9>
Prime Minister of Australia
The leaders of the three parties , Alfred Deakin , George Reid and Chris Watson each served as Prime Minister before losing a vote of confidence . As a result
of the Labor Party 's split over conscription , Billy Hughes and his supporters were expelled from the Labor Party in November 1916 . He subsequently continued
on as prime minister at the head of the new National Labor Party , which had only 14 members out of a total of 75 in the House of Representatives . The
Commonwealth Liberal Party -- despite still forming the Official Opposition -- provided confidence and supply until February 1917 , when the two parties agree
to merge and form the Nationalist Party . During the 1975 constitutional crisis , on 11 November 1975 , the governor - general , Sir John Kerr , dismissed the
Labor Party 's Gough Whitlam as Prime Minister . Despite Labor holding a majority in the House of Representatives , Kerr appointed the Leader of the Opposition
, Liberal leader Malcolm Fraser as caretaker Prime Minister , conditional on the passage of the Whitlam government 's Supply bills through the Senate and the
calling of an election for both houses of parliament . Fraser accepted these terms and immediately advised a double dissolution .
</item 9>

<item 10>
Prime Minister of Australia
The governor - general , Lord Casey , commissioned the Leader of the Country Party , John McEwen , to form a government until the Liberal Party elected a new
leader . McEwen was Prime Minister for 23 days , until the election of ( then Senator ) John Gorton . Excluding the brief transition periods during changes of
government or leadership elections , there have only been a handful of cases where someone other than the leader of the majority party in the House of
Representatives was Prime Minister : Federation occurred on 1 January 1901 , but elections for the first parliament were not scheduled until late March . In the
interim , an unelected caretaker government was necessary . In what is now known as the Hopetoun Blunder , the governor - general , Lord Hopetoun , invited Sir
William Lyne , the premier of the most populous state , New South Wales , to form a government . Lyne was unable to do so and returned his commission in favour
of Edmund Barton , who became the first Prime Minister and led the inaugural government into and beyond the election . During the second parliament , three
parties ( Free Trade , Protectionist and Labor ) had roughly equal representation in the House of Representatives .
</item 10>

<item 11>
Prime Minister of Australia
from the throne Joint meetings Question time Matter of public importance Readings of bills Queen 's Consent Royal assent List of Acts of the Parliament of
Australia Committees : Senate House of Reps Elections Last Next List Double dissolution Senate : Single transferable vote House of Representatives : Instant -
runoff voting Two - party - preferred vote Divisions By - elections Caretaker government Court of Disputed Returns Locations Parliament House , Melbourne Old
Parliament House Parliament House ,
</item 11>

<item 12>
Prime Minister of Australia
Vic , 1901 -- 1913 ( retired ) -- 4th Deakin ( 5 ) Andrew Fisher ( 1862 -- 1928 ) Labor 29 April 1910 24 June 1913 Wide Bay , Qld , 1901 -- 1915 ( resigned )
1910 2nd Fisher 6 Joseph Cook ( 1860 -- 1947 ) Commonwealth Liberal 24 June 1913 17 September 1914 Parramatta , NSW , 1901 -- 1921 ( resigned ) 1913 Cook ( 5 )
Andrew Fisher ( 1862 -- 1928 ) Labor 17 September 1914 27 October 1915 Wide Bay , Qld , 1901 -- 1915 ( resigned ) 1914 3rd Fisher Billy Hughes ( 1862 -- 1952 )
Labor 27 October 1915 14 November 1916 West Sydney , NSW , 1901 -- 1917 Bendigo , Vic , 1917 -- 1922 North Sydney , NSW , 1922 -- 1949 Bradfield , NSW ,
</item 12>

<item 13>
Prime Minister of Australia
Page was the leader of the smaller party in the governing coalition , the Country Party . He held the office for three weeks until the UAP elected a new leader
, Robert Menzies . In August 1941 Menzies resigned as Prime Minister . The UAP was so bereft of leadership at this time that the Country Party leader Arthur
Fadden was invited to become Prime Minister , although the Country Party was the smaller of the two coalition parties . The government depended on support from
two independents , who two months later voted against Fadden 's budget and brought the government down , paving the way for John Curtin to be appointed as Labor
Prime Minister . In July 1945 John Curtin died suddenly . His deputy , Frank Forde , was sworn in the next day as Prime Minister , although the Labor Party had
not had an opportunity to meet and elect a new leader . Forde served for eight days until Ben Chifley was elected leader . Chifley was then sworn in , replacing
Forde , who became Australia 's shortest - serving Prime Minister . Harold Holt disappeared while swimming on 17 December 1967 and was declared presumed dead on
19 December .
</item 13>

<item 14>
Prime Minister of Australia
Other commentators argue that the Governor General acted improperly in 1975 as Whitlam still retained the confidence of the House of Representatives , and there
are no generally accepted conventions to guide the use of the Governor General 's reserve powers in this circumstance. . However , there is no constitutional
requirement that the Prime Minister sit in the House of Representatives , or even be a member of the federal parliament ( subject to a constitutionally
prescribed limit of three months ) , though by convention this is always the case . The only case where a member of the Senate was appointed Prime Minister was
John Gorton , who subsequently resigned his Senate position and was elected as a member of the House of Representatives ( Senator George Pearce was acting Prime
Minister for seven months in 1916 while Billy Hughes was overseas ; and Senator Mathias Cormann acted for a few days in February 2018 while Malcolm Turnbull was
overseas ) . Malcolm Turnbull has held the office of Prime Minister since 15 September 2015 . He received his commission after replacing Tony Abbott as the
leader of the Liberal Party , the dominant party in the Coalition government , following the outcome of the September 2015 Liberal leadership ballot .
</item 14>

<item 15>
Prime Minister of Australia
He served under the United Australia Party and the Liberal Party respectively . The shortest - serving Prime Minister was Frank Forde , who was appointed to the
position on 6 July 1945 after the death of John Curtin , and served until 13 July 1945 when Ben Chifley was elected leader of the Australian Labor Party .
Parties Australian Labor Party Liberal Party of Australia Australian Country Party Nationalist Party of Australia United Australia Party Commonwealth Liberal
Party National Labor Party Free Trade Party Protectionist Party No . Name ( birth -- death ) Portrait Party Term of office Electorate served Elections won
Ministry Ref Sir Edmund Barton ( 1849 -- 1920 ) Protectionist 1 January 1901 24 September 1903 Hunter , NSW , 1901 -- 1903 ( resigned ) 1901 Barton Alfred
Deakin ( 1856 -- 1919 ) Protectionist 24 September 1903 27 April 1904 Ballaarat , Vic , 1901 -- 1913 ( retired ) 1903 1st Deakin Chris Watson ( 1867 -- 1941 )
Labour 27 April 1904 18 August 1904 Bland , NSW ,
</item 15>

<item 16>
Prime Minister of Australia
Only one Prime Minister who had left the Federal Parliament ever returned . Stanley Bruce was defeated in his own seat in 1929 while Prime Minister , but was
re-elected to parliament in 1931 . Other Prime Ministers were elected to parliaments other than the Australian federal parliament : Sir George Reid was elected
to the UK House of Commons ( after his term as High Commissioner to the UK ) ; and Frank Forde was re-elected to the Queensland Parliament ( after his term as
High Commissioner to Canada , and a failed attempt to re-enter the Federal Parliament ) . Privileges of office The Lodge Kirribilli House Prime Ministerial car
Official aircraft Acting and interim Prime Ministers ( edit ) From time to time Prime Ministers are required to leave the country on government business and a
deputy acts in their place during that time . In the days before jet aircraft , such absences could be for extended periods . For example , William Watt was
acting prime Minister for 16 months , from April 1918 until August 1919 , when Prime Minister Billy Hughes was away at the Paris Peace Conference , and Senator
George Pearce was acting Prime Minister for more than seven months in 1916 .
</item 16>

<item 17>
Prime Minister of Australia
Retrieved 2008 - 10 - 21 . Further reading ( edit ) Strangio , Paul ; t'Hart , Paul & Walter , James ( 2016 ) . Settling the Office : The Australian Prime
Ministership from Federation to Reconstruction . Melbourne : Melbourne University Press . ISBN 9780522868722 . Strangio , Paul ; t'Hart , Paul & Walter , James
( 2017 ) . The Pivot of Power : Australian Prime Ministers and Political Leadership , 1949 - 2016 . Melbourne : Melbourne University Press . ISBN 9780522868746
. External links ( edit ) Wikimedia Commons has media related to Prime Minister of Australia . Library resources about Prime Minister of Australia Resources in
your library Resources in other libraries Official website of the Prime Minister of Australia Department of Prime Minister and Cabinet Australia 's Prime
Ministers -- National Archives of Australia reference site and research portal Biographies of Australia 's Prime Ministers / National Museum of Australia
Classroom resources on Australian Prime Ministers Prime Ministers of Australia ( list ) Barton Deakin Watson Reid Deakin Fisher Deakin Fisher Cook Fisher Hughes
Bruce Scullin Lyons Page Menzies Fadden Curtin Forde
</item 17>

<item 18>
Prime Minister of Australia
Vic , 1934 -- 1966 ( resigned ) -- 1st Menzies 2nd Menzies 1940 3rd Menzies 13 Arthur Fadden ( 1894 -- 1973 ) Country ( Coalition ) 28 August 1941 7 October
1941 Darling Downs , Qld 1936 -- 1949 McPherson , Qld 1949 -- 1958 ( retired ) -- Fadden 14 John Curtin ( 1885 -- 1945 ) Labor 7 October 1941 5 July 1945 †
Fremantle , WA , 1928 -- 1931 ( defeated ) ; 1934 -- 1945 ( died ) -- 1st Curtin 1943 2nd Curtin 15 Frank Forde ( 1890 -- 1983 ) Labor 6 July 1945 13 July 1945
Capricornia , Qld , 1922 -- 1946 ( defeated ) -- Forde 16 Ben Chifley ( 1885 -- 1951 ) Labor 13 July 1945 19 December 1949 Macquarie , NSW ,
</item 18>

<item 19>
Prime Minister of Australia
Privileges of office ( edit ) Salary ( edit ) Prime Ministerial salary history Effective date Salary 2 June 1999 $289,270 6 September 2006 $309,270 1 July 2007
$330,356 1 October 2009 $340,704 1 August 2010 $354,671 1 July 2011 $366,366 1 December 2011 $440,000 15 March 2012 $481,000 1 July 2012 $495,430 1 July 2013
$507,338 1 January 2016 $517,504 1 July 2017 $527,852 On 1 July 2017 , the Australian Government 's Remuneration Tribunal adjusted the Prime Ministerial salary
, raising it to its current amount of $527,852 . Allowances ( edit ) Prime Ministers Curtin , Fadden , Hughes , Menzies and Governor - General The Duke of
Gloucester 2nd from left , in 1945 . Whilst in office , the Prime Minister has two official residences . The primary official residence is The Lodge in Canberra
.
</item 19>

<item 20>
Prime Minister of Australia
NSW , 1969 -- 1996 ( resigned ) -- 1st Keating 1993 2nd Keating 25 John Howard ( 1939 -- ) Liberal ( Coalition ) 11 March 3 December 2007 Bennelong , NSW , 1974
-- 2007 ( defeated ) 1st Howard 1998 2nd Howard 2001 3rd Howard 4th Howard 26 Kevin Rudd ( 1957 -- ) Labor 3 December 2007 24 June Griffith , Qld , 1998 -- 2013
( resigned ) 2007 1st Rudd 27 Julia Gillard ( 1961 -- ) Labor 24 June 27 June 2013 Lalor , Vic , 1998 -- 2013 ( retired ) -- 1st Gillard 2nd Gillard ( 26 )
Kevin Rudd ( 1957 -- ) Labor 27 June 2013 18 September 2013 Griffith , Qld , 1998 -- 2013 ( resigned ) -- 2nd Rudd 28 Tony Abbott ( 1957 -- ) Liberal (
Coalition ) 18 September 2013 15 September 2015 Warringah ,
</item 20>
=== END ITEM id=6192e2f75f4ab462 ===

=== ITEM id=402730a5cb60fc17 ===
Gold sentences and facts:
Sentence 0: The City Heiress is a play by Aphra Behn produced in 1682.
  Fact 0.0: The City Heiress is a play by Aphra Behn.
  Fact 0.1: The City Heiress was produced in 1682.
Sentence 1: Aphra Behn ( ; 14 December 1640?
  Fact 1.0: Aphra Behn's birth date is listed as 14 December 1640, marked with a question mark as uncertain.
Sentence 2:  (baptismal date)–16 April 1689) was a British playwright, poet, translator and fiction writer from the Restoration era.
  Fact 2.0: The 14 December 1640 date for Aphra Behn is a baptismal date.
  Fact 2.1: Aphra Behn died on 16 April 1689.
  Fact 2.2: Aphra Behn was a British playwright.
  Fact 2.3: Aphra Behn was a poet.
  Fact 2.4: Aphra Behn was a translator.
  Fact 2.5: Aphra Behn was a fiction writer.
  Fact 2.6: Aphra Behn was from the Restoration era.

Retrieved items:
<item 1>
Lillian Hellman
Lillian Florence Hellman (June 20, 1905 – June 30, 1984) was an American dramatist and screenwriter known for her success as a playwright on Broadway, as well
as her left-wing sympathies and political activism.

 She was blacklisted after her appearance before the House Committee on Un-American Activities (HUAC) at the height of the anti-communist campaigns of 1947–52.

 Although she continued to work on Broadway in the 1950s, her blacklisting by the American film industry caused a drop in her income.

 Many praised Hellman for refusing to answer questions by HUAC, but others believed, despite her denial, that she had belonged to the Communist Party.
</item 1>

<item 2>
The Heiress (1786 play)
The Heiress is a comedy play by the British playwright and soldier John Burgoyne.

 The play debuted at the Drury Lane Theatre on 14 January 1786.

 It concerns the engagement of Lord Gayville to Miss Alscrip, a fashionable woman he believes to be an heiress.

 Gayville later discovers that the woman who really stands to inherit the fortune is his true love Miss Clifford.

 The play was an enormous success, running for 31 performances in its initial season and being revived again the following year.

 The play was initially anonymous, but Burgoyne was soon widely reported to be the author and he acknowledged this after the play's debut.
</item 2>

<item 3>
The Last Mile (play)
The Last Mile is a Broadway play by John Wexley that ran for 289 performances from February 13, 1930 to October 1930 at the Sam H. Harris Theatre.

 It was produced by Herman Shumlin and staged by Chester Erskine.

 It is set in the death row wing of a prison.

 The lead role of John "Killer" Mears was first played by Spencer Tracy, and it was the role that bought him to the attention of Hollywood.

 It was later played for a time by Clark Gable.

 The play was adapted into a 1932 film starring Preston Foster and into a 1959 film starring Mickey Rooney.
</item 3>

<item 4>
The City Heiress
The City Heiress is a play by Aphra Behn produced in 1682.

 The play conforms to the general rules of Restoration comedy, but it also keeps Behn's own highly Royalist political point of view.
</item 4>

<item 5>
Sheila Levine Is Dead and Living in New York
Sheila Levine Is Dead and Living in New York is a 1975 film directed by Sidney J. Furie, about a shy young woman who moves to New York City and falls in love
with the boyfriend of her extroverted roommate.

 The film was co-written by Kenny Solms and Gail Parent, and based on her novel.

 The film was shot on location in New York City.
</item 5>

<item 6>
Lowell Sherman
Lowell J. Sherman (October 11, 1885 – December 28, 1934) was an American actor and film director.

 At a time when it was highly unusual, he was both the actor and director on several films in the early 1930s, before completely transitioning to the role of
director.

 At the height of his career, after scoring huge successes with his direction of the films "She Done Him Wrong" and "Morning Glory" (which starred Mae West and
won her first Academy Award for Katharine Hepburn respectively), he succumbed to pneumonia after a brief illness.
</item 6>

<item 7>
Marisha Chamberlin
Marisha Anne Chamberlain (born January 6, 1952) is an American writer.

 Her most recent work, the libretto for "Mortals & Angels", a collaboration with American composer Carol Barnett, premiered at Carnegie Hall in 2016, a
companion piece to their widely produced collaborative piece, "The World Beloved: A Bluegrass Mass".

 Her stage plays, both original works and adaptations are widely produced.

 Her debut novel, "The Rose Variations", was published by Soho Press in 2009.

 Her play, "Scheherazade", won the Dramatists Guild/CBS National Award, and in her screenplay version, played on public television across the country, and was
screened at the British Film Institute Festival in the category of Best of American Public Television.
</item 7>

<item 8>
J. California Cooper
Joan Cooper (November 10, 1931, Berkeley, California – September 20, 2014, Seattle, Washington), known by her pen name, J. California Cooper, was an American
playwright and author.

 She wrote 17 plays and was named Black Playwright of the Year in 1978 for her play "Strangers".
</item 8>

<item 9>
Jane Rhodes
Jane Marie Andrée Rhodes (March 13, 1929 – May 7, 2011) was a French opera singer whose voice encompassed both the soprano and high mezzo-soprano ranges.

 Her most celebrated role was Carmen, which she sang in the opera's first ever staging at the Palais Garnier.

 She also created the roles of Isadora in Marcel Landowski's "Le Fou" and Maguelone in Georges Delerue's "Le Chevalier de Neige" and sang Renata in the first
recorded performance of Prokofiev's "The Fiery Angel".

 Admired for both her voice and her glamorous stage presence, she was nicknamed the "Bardot of the Opéra".

 She was married to conductor Roberto Benzi.
</item 9>

<item 10>
Kim Edwards
Kim Edwards (born May 4, 1958) is an American author and educator.

 She was born in Killeen, Texas, grew up in the Finger Lakes region of upstate New York, and graduated from Colgate University and The University of Iowa, where
she earned an MFA in fiction and an MA in linguistics.

 She is the author of a story collection, "The Secrets of a Fire King", which was a finalist for the PEN/Hemingway Award; her stories have been published in
"The Paris Review, Story, Ploughshares, Zoetrope", and many other periodicals.

 She has received many awards for the short story as well, including a Pushcart Prize, the National Magazine Award, the Nelson Algren Award, and inclusion in
both "The Best American Short Stories" and the Symphony Space program ‘Selected Shorts.’

 She is the recipient of a Whiting Writers’ Award, as well as grants from the Pennsylvania and Kentucky Arts Councils, the Kentucky Foundation for Women, and
the National Endowment for the Arts.
</item 10>

<item 11>
What the Butler Saw (play)
What the Butler Saw is a farce written by the English playwright Joe Orton.

 It was premièred at the Queen's Theatre in London on 5 March 1969.

 It was Orton's final play and the second to be performed after his death, following "Funeral Games" in 1968.
</item 11>

<item 12>
Maurice Browne
Maurice Browne (12 February 1881 – 21 January 1955), born in Reading, England, was best known as a theater producer in the United States and the UK.

 The Cambridge-educated Browne was also a poet, actor, and theater director.

 He has been credited, along with his then-wife Ellen Van Volkenburg, with being the founder of the Little Theatre Movement in America through his work with the
Chicago Little Theatre.

 Browne and Van Volkenburg went on to found the department of drama at the Cornish School in Seattle in 1918, now Cornish College of the Arts.

 Browne's greatest triumph came in 1929 when he produced "Journey's End", by R. C. Sherriff in London.
</item 12>

<item 13>
Marc Blitzstein
Marcus Samuel Blitzstein (March 2, 1905January 22, 1964), was an American composer, lyricist, and librettist.

 He won national attention in 1937 when his pro-union musical "The Cradle Will Rock", directed by Orson Welles, was shut down by the Works Progress
Administration.

 He is known for "The Cradle Will Rock" and for his Off-Broadway translation/adaptation of "The Threepenny Opera" by Bertolt Brecht and Kurt Weill.

 His works also include the opera "Regina", an adaptation of Lillian Hellman's play "The Little Foxes"; the Broadway musical "Juno", based on Seán O'Casey's
play "Juno and the Paycock"; and "No for an Answer".

 He completed translation/adaptations of Brecht's and Weill's musical play "Rise and Fall of the City of Mahagonny" and of Brecht's play "Mother Courage and Her
Children" with music by Paul Dessau.
</item 13>

<item 14>
Jane Henschel
Jane Henschel (born 2 March 1952) is an American operatic mezzo soprano.

 Henschel, who was born in Wisconsin, studied at the University of Southern California, and then pursued further studies in Germany, where she has made her
home.

 Her numerous opera appearances include Baba the Turk in Igor Stravinsky's "The Rake’s Progress" with Glyndebourne Festival Opera, the Saito Kinen Festival
Matsumoto, and the Salzburg festival; Brangäne in Richard Wagner’s "Die Walküre" with Paris Opéra and the Los Angeles Opera; the Principessa in Giacomo
Puccini’s "Suor Angelica" with conductor Riccardo Chailly and the Royal Concertgebouw Orchestra; Blanche de la Force in Francis Poulenc’s "Dialogues des
Carmélites" in Amsterdam; Kostelnicka Buryjovka in Leoš Janáček’s "Jenůfa" under Seiji Ozawa in Japan; and the Kabanicka in Janáček’s "Katya Kabanova" at the
Salzburg Festival among others.
</item 14>

<item 15>
The Autumn Garden
The Autumn Garden is a 1951 play by Lillian Hellman.

 The play is set in September, 1949 in a summer home in a resort on the Gulf of Mexico, about 100 miles from New Orleans.

 The play is a study of the defeats, disappointments and diminished expectations of people reaching middle age.

 For inspiration, Hellman drew on her memories of her time in her aunts' boardinghouse.

 Dashiell Hammett, who had been Hellman's lover for 20 years, helped her write the play and received 15 percent of the royalties.

 Of all Hellman's plays it was her favorite.
</item 15>

<item 16>
Lillian Hellman: An Imperious Life
Lillian Hellman: An Imperious Life is a 2014 book by Dorothy Gallagher.

 It is a critical biography of the American playwright and writer Lillian Hellman.
</item 16>

<item 17>
Dana Ivey
Dana Robins Ivey (born August 12, 1941) is an American actress.

 She is a five-time Tony Award nominee for her work on Broadway, and won the 1997 Drama Desk Award for Outstanding Featured Actress in a Play for her work in
both "Sex and Longing" and "The Last Night of Ballyhoo".

 Her film appearances include "The Color Purple" (1985), "Dirty Rotten Scoundrels" (1988), "The Addams Family" (1991), "Two Weeks Notice" (2002), "Rush Hour 3"
(2007) and "The Help" (2011).
</item 17>

<item 18>
Betty Ann Davies
Betty Ann Davies (24 December 1910 – 14 May 1955) was a British stage and film actress active from the 1920s to the 1950s.

 She died young in 1955 aged 44 following an operation.

 Miss Davies made her first stage appearance at the Palladium in a revue in 1924.

 The following year she joined Cochran's Young Ladies in revues such as "One Dam Thing After Another" and "This Year of Grace".

 Betty Ann Davies enjoyed a long and distinguished West End career which included "The Good Companions" 1934, "Morning Star" 1942, and "Blithe Spirit" 1943.

 Her outstanding stage triumph was in the role of Blanche du Bois, which she took over from Vivien Leigh, in the original West End production of " A Streetcar
Named Desire".

 Miss Davis appeared in 38 films, and was active in TV at the time of her death.

 She left one son Brook Blackford.
</item 18>

<item 19>
Elswyth Thane
Helen Elswyth Thane Ricker Beebe (May 16, 1900 – July 31, 1984) was an American romance novelist.

 Born in Burlington, Iowa, she was the daughter of a local teacher and high school principal.

 The family moved to New York City in 1918, and "Helen Ricker" changed her name to "Elswyth Thane".

 She began working as a freelance writer in the 20s, and became a newspaper writer and a Hollywood screenwriter.

 Her first novel, "Riders of the Wind", was published in 1926.

 Her novel, "The Tudor Wench", about Elizabeth I of England, was made into a play.

 She was a collector of scarves.
</item 19>

<item 20>
Aphra Behn
Aphra Behn ( ; 14 December 1640?

 (baptismal date)–16 April 1689) was a British playwright, poet, translator and fiction writer from the Restoration era.

 As one of the first English women to earn her living by her writing, she broke cultural barriers and served as a literary role model for later generations of
women authors.

 Rising from obscurity, she came to the notice of Charles II, who employed her as a spy in Antwerp.

 Upon her return to London and a probable
</item 20>
=== END ITEM id=402730a5cb60fc17 ===

=== ITEM id=d6987b094ce0cc53 ===
Gold sentences and facts:
Sentence 0: When following the western side of the African coastline from the equator , however , the Cape of Good Hope marks the point where a ship begins to travel more eastward than southward . Thus , the first modern rounding of the cape in 1488 by Portuguese explorer Bartolomeu Dias was a milestone in the attempts by the Portuguese to establish direct trade relations with the Far East ( although Herodotus mentioned a claim that the Phoenicians had done so far earlier ) . Dias called the cape Cabo das Tormentas ( `` Cape of Storms '' ; Dutch : Stormkaap ) , which was the original name of the `` Cape of Good Hope '' .
  Fact 0.0: When following the western side of the African coastline from the equator, the Cape of Good Hope marks the point where a ship begins to travel more eastward than southward.
  Fact 0.1: Portuguese explorer Bartolomeu Dias made the first modern rounding of the Cape of Good Hope in 1488.
  Fact 0.2: The 1488 rounding of the cape by Bartolomeu Dias was a milestone in the attempts by the Portuguese to establish direct trade relations with the Far East.
  Fact 0.3: Herodotus mentioned a claim that the Phoenicians had rounded the cape far earlier.
  Fact 0.4: Bartolomeu Dias called the cape Cabo das Tormentas.
  Fact 0.5: Cabo das Tormentas means 'Cape of Storms' in English.
  Fact 0.6: The Dutch name for Cabo das Tormentas is Stormkaap.
  Fact 0.7: Cabo das Tormentas was the original name of the Cape of Good Hope.

Retrieved items:
<item 1>
North Pole
Corte - Real M. Corte - Real Frobisher Gilbert Davis Hudson Discovery Bylot Baffin Munk I. Fyodorov Gvozdev HMS Resolution J. Cook HMS Discovery Clerke
Mackenzie Kotzebue J. Ross HMS Griper Parry HMS Hecla Lyon HMS Fury Hoppner Crozier J.C. Ross Coppermine Expedition Franklin Back Dease Simpson HMS Blossom
Beechey Franklin 's lost expedition HMS Erebus HMS Terror Collinson Rae -- Richardson Expedition Rae J. Richardson Austin McClure Expedition HMS Investigator
McClure HMS Resolute Kellett Belcher Kennedy Bellot Isabel Inglefield 2nd Grinnell Expedition USS Advance Kane Fox McClintock HMS Pandora Young Fram Sverdrup
Gjøa Amundsen Rasmussen Karluk Stefansson Bartlett St.
</item 1>

<item 2>
Cape of Good Hope
Fra Mauro also comments that the account of the expedition , together with the relation by Strabo of the travels of Eudoxus of Cyzicus from Arabia to Gibraltar
through the southern Ocean in Antiquity , led him to believe that the Indian Ocean was not a closed sea and that Africa could be circumnavigated by her southern
end ( Text from Fra Mauro map , 11 , G2 ) . This knowledge , together with the map depiction of the African continent , probably encouraged the Portuguese to
intensify their effort to round the tip of Africa . Map showing the Cape Peninsula , illustrating the position of the Cape of Good Hope . The main mountains and
their peaks , including Table Mountain , and its relation to the City of Cape Town are shown . Map of the Cape of Good Hope and Cape Agulhas the southernmost
point of Africa . Main article : Cape Colony Reproduction of the Cross of Vasco da Gama at the Cape of Good Hope .
</item 2>

<item 3>
Cape of Good Hope
Legends ( edit ) The Cape of Good Hope is the legendary home of The Flying Dutchman . Crewed by tormented and damned ghostly sailors , it is doomed forever to
beat its way through the adjacent waters without ever succeeding in rounding the headland . Adamastor is a Greek - type mythological character invented by the
Portuguese poet Luís de Camões in his epic poem Os Lusíadas ( first printed in 1572 ) , as a symbol of the forces of nature Portuguese navigators had to
overcome during their discoveries and more specifically of the dangers Portuguese sailors faced when trying to round the Cape of Storms . See also ( edit ) Cape
Peninsula Cape Horn , its South American counterpart Cape Point Western Cape History of Cape Colony Simon 's Town Postage stamps and postal history of the Cape
of Good Hope References ( edit ) Jump up ^ Every word in isolation ( ˌkaːp də ˌɣudə ˈɦoːp ) . Jump up ^ `` Cape of Good Hope , South Africa - 360 ° Aerial
Panoramas '' . Jump up ^ The first circumnavigation of Africa .
</item 3>

<item 4>
Cape of Good Hope
It remained a British colony until being incorporated into the independent Union of South Africa in 1910 ( now known as the Republic of South Africa ) . The
Portuguese government erected two navigational beacons , Dias Cross and Gama Cross , to commemorate Vasco da Gama and Bartolomeu Dias as explorers who as
mentioned were the first explorers to reach the cape . When lined up , the crosses point to Whittle Rock ( 34 ° 21 ′ 24.63 '' S 18 ° 28 ′ 26.36 '' E ﻿ / ﻿
34.3568417 ° S 18.4739889 ° E ﻿ / - 34.3568417 ; 18.4739889 ) , a large , permanently submerged shipping hazard in False Bay . Two other beacons in Simon 's
Town provide the intersection . Geography ( edit ) Sign at the Cape of Good Hope The Cape of Good Hope is at the southern tip of the Cape Peninsula , about 2.3
kilometres ( 1.4 mi ) west and a little south of Cape Point on the south - east corner .
</item 4>

<item 5>
North Pole
Anna Brusilov Albanov Konrad Wiese Nagórski Taymyr / Vaygach Vilkitsky Maud Amundsen AARI Samoylovich Begichev Urvantsev Sadko Ushakov Glavsevmorput Schmidt
Aviaarktika Shevelev Sibiryakov Voronin Chelyuskin Krassin Gakkel Nuclear - powered icebreakers NS Lenin Arktika class Antarctic Continent History Expeditions
Southern Ocean Roché Bouvet Kerguelen HMS Resolution J. Cook HMS Adventure Furneaux Smith San Telmo Vostok Bellingshausen Mirny Lazarev Bransfield Palmer Davis
Weddell Morrell Astrolabe Dumont d'Urville United States Exploring Expedition USS Vincennes Wilkes USS Porpoise Ringgold Ross expedition HMS Erebus ( J.C. Ross
Abernethy ) HMS Terror ( Crozier ) Cooper Challenger expedition HMS Challenger Nares Murray Jason C.A.
</item 5>

<item 6>
Cape of Good Hope
Somewhere along the coast of East Africa , he found the remains of the ship . Due to its appearance and the story told by the natives , Eudoxus concluded that
the ship was from Gades and had sailed anti-clockwise around Africa , passing the Cape and entering the Indian Ocean . This inspired him to repeat the voyage
and attempt a circumnavigation of the continent . Organising the expedition on his own account he set sail from Gades and began to work down the African coast .
The difficulties were too great , however , and he was obliged to return to Europe . After this failure he again set out to circumnavigate Africa . His eventual
fate is unknown . Although some , such as Pliny , claimed that Eudoxus did achieve his goal , the most probable conclusion is that he perished on the journey .
In the 1450 Fra Mauro map , the Indian Ocean is depicted as connected to the Atlantic .
</item 6>

<item 7>
Cape of Good Hope
Jump up ^ The first circumnavigation of Africa . livius.org Jump up ^ Sarah Mytton Maury ( 1848 ) . Englishwoman In America . p. 33 . Jump up ^ Along the
Clipper Way , Francis Chichester ; page 78 . Hodder & Stoughton , 1966 . ISBN 0 - 340 - 00191 - 7 Jump up ^ Map of the Park , showing the Cape of Good Hope
section ( retrieved 27 March 2010 ) . Jump up ^ Tozer , Henry F. ( 1997 ) . History of Ancient Geography . Biblo & Tannen . pp. 189 -- 190 . ISBN 0 - 8196 -
0138 - 1 . ; online at Google Books Jump up ^ Tozer , Henry F. ( 1997 ) . History of Ancient Geography . Biblo & Tannen . pp. xxiii . ISBN 0 - 8196 - 0138 - 1 .
; online at Google Books Jump up ^ Marco Polo , p.
</item 7>

<item 8>
Cape of Good Hope
In the Early Modern Era , the first European to reach the cape was the Portuguese explorer Bartolomeu Dias on 12 March 1488 , who named it the `` Cape of Storms
'' ( Cabo das Tormentas ) . It was later renamed by John II of Portugal as `` Cape of Good Hope '' ( Cabo da Boa Esperança ) because of the great optimism
engendered by the opening of a sea route to India and the East . The land around the cape was home to the Khoikhoi people when the Dutch first settled there in
1652 . The Khoikhoi had arrived in these parts about fifteen hundred years before . They were called Hottentots by the Dutch , a term that has now come to be
regarded as pejorative . Dutch colonial administrator Jan van Riebeeck established a resupply camp for the Dutch East India Company some 50 km north of the cape
in Table Bay on 6 April 1652 and this eventually developed into Cape Town . Supplies of fresh food were vital on the long journey around Africa and Cape Town
became known as `` The Tavern of the Seas '' .
</item 8>

<item 9>
South Pole
Fyodorov Krenkel NP - 36 NP - 37 Sedov Badygin Wiese USS Nautilus USS Skate Plaisted Herbert NS Arktika Barneo Arktika 2007 Mir submersibles Sagalevich
Chilingarov Iceland Greenland Pytheas Brendan Papar Vikings Naddodd Svavarsson Arnarson Norse colonization of the Americas Ulfsson Galti Erik the Red Christian
IV 's expeditions J. Hall Cunningham Lindenov C. Richardson Danish colonization Egede Scoresby Jason Nansen Sverdrup Peary Rasmussen Northwest Passage Northern
Canada Cabot G. Corte - Real M. Corte - Real Frobisher Gilbert Davis Hudson Discovery Bylot Baffin Munk I. Fyodorov Gvozdev HMS Resolution J. Cook HMS Discovery
Clerke Mackenzie Kotzebue J. Ross HMS Griper Parry HMS Hecla Lyon HMS Fury Hoppner Crozier J.C.
</item 9>

<item 10>
South Pole
Evans Crean Lashly Filchner Australasian Antarctic Expedition SY Aurora Mawson Far Eastern Party Imperial Trans - Antarctic Expedition Endurance Ernest
Shackleton Wild James Caird Ross Sea party Mackintosh Shackleton -- Rowett Expedition Quest IPY IGY Modern research Christensen Byrd BANZARE BGLE Rymill New
Swabia Ritscher Operation Tabarin Marr Operation Highjump Captain Arturo Prat Base British Antarctic Survey Operation Windmill Ketchum Ronne Expedition F. Ronne
E. Ronne Schlossbach Operation Deep Freeze McMurdo Station Commonwealth Trans - Antarctic Expedition Hillary V. Fuchs Soviet Antarctic Expeditions 1st Somov
Klenova Mirny 2nd Tryoshnikov 3rd Tolstikov Antarctic Treaty System Transglobe Expedition Fiennes Burton Lake Vostok Kapitsa Farthest South South Pole HMS
Resolution J. Cook HMS Adventure Furneaux Weddell HMS Erebus J.C.
</item 10>

<item 11>
South Pole
Exploration ( edit ) See also : History of Antarctica , List of Antarctic expeditions , Heroic Age of Antarctic Exploration , and Farthest South Pre-1900 ( edit
) In 1820 , several expeditions claimed to have been the first to have sighted Antarctica , with the very first being the Russian expedition led by Faddey
Bellingshausen and Mikhail Lazarev . The first landing was probably just over a year later when American Captain John Davis , a sealer , set foot on the ice .
The basic geography of the Antarctic coastline was not understood until the mid-to - late 19th century . American naval officer Charles Wilkes claimed (
correctly ) that Antarctica was a new continent , basing the claim on his exploration in 1839 -- 40 , while James Clark Ross , in his expedition of 1839 -- 43 ,
hoped that he might be able to sail all the way to the South Pole . ( He was unsuccessful . ) 1900 -- 1950 ( edit ) Amundsen 's party at the South Pole ,
December 1911 .
</item 11>

<item 12>
Cape of Good Hope
Contemporary scientific knowledge instead states the southernmost point of Africa is Cape Agulhas about 150 kilometres ( 90 mi ) to the east - southeast . The
currents of the two oceans meet at the point where the warm - water Agulhas current meets the cold water Benguela current and turns back on itself . That
oceanic meeting point fluctuates between Cape Agulhas and Cape Point ( about 1.2 kilometres ( 0.75 mi ) east of the Cape of Good Hope ) . When following the
western side of the African coastline from the equator , however , the Cape of Good Hope marks the point where a ship begins to travel more eastward than
southward . Thus , the first modern rounding of the cape in 1488 by Portuguese explorer Bartolomeu Dias was a milestone in the attempts by the Portuguese to
establish direct trade relations with the Far East ( although Herodotus mentioned a claim that the Phoenicians had done so far earlier ) . Dias called the cape
Cabo das Tormentas ( `` Cape of Storms '' ; Dutch : Stormkaap ) , which was the original name of the `` Cape of Good Hope '' .
</item 12>

<item 13>
South Pole
Larsen `` Heroic Age '' Belgian Antarctic Expedition Belgica de Gerlache Lecointe Amundsen Cook Arctowski Racoviță Dobrowolski Southern Cross Southern Cross
Borchgrevink Discovery Discovery Discovery Hut Gauss Gauss Drygalski Swedish Antarctic Expedition Antarctic O. Nordenskjöld C.A. Larsen Scottish Antarctic
Expedition Bruce Scotia Orcadas Base Nimrod Expedition Nimrod French Antarctic Expeditions Pourquoi - Pas Charcot Japanese Antarctic Expedition Shirase Amundsen
's South Pole expedition Fram Amundsen Framheim Polheim Terra Nova Terra Nova Scott Wilson E.R.
</item 13>

<item 14>
Cape of Good Hope
They can navigate without a compass , because they have an astrologer , who stands on the side and , with an astrolabe in hand , gives orders to the navigator
`` . ( Text from the Fra Mauro map , 09 - P25 . ) Fra Mauro explained that he obtained the information from `` a trustworthy source '' , who traveled with the
expedition , possibly the Venetian explorer Niccolò da Conti who happened to be in Calicut , India at the time the expedition left : `` What is more , I have
spoken with a person worthy of trust , who says that he sailed in an Indian ship caught in the fury of a tempest for 40 days out in the Sea of India , beyond
the Cape of Soffala and the Green Islands towards west - southwest ; and according to the astrologers who act as their guides , they had advanced almost 2,000
miles . Thus one can believe and confirm what is said by both these and those , and that they had therefore sailed 4,000 miles '' .
</item 14>

<item 15>
Cape of Good Hope
Contents ( hide ) 1 History 2 Geography 3 Fauna 3.1 Chacma baboons 4 Flora 5 Legends 6 See also 7 References 8 External links History ( edit ) Eudoxus of
Cyzicus ( / ˈjuːdəksəs / ; Greek : Εὔδοξος , Eúdoxos ; fl . c. 130 BC ) was a Greek navigator for Ptolemy VIII , king of the Hellenistic Ptolemaic dynasty in
Egypt , who found the wreck of a ship in the Indian Ocean that appeared to have come from Gades ( today 's Cádiz in Spain ) , rounding the Cape . When Eudoxus
was returning from his second voyage to India the wind forced him south of the Gulf of Aden and down the coast of Africa for some distance . Somewhere along the
coast of East Africa , he found the remains of the ship .
</item 15>

<item 16>
Trade winds
They also learned that to reach South Africa , they needed to go far out in the ocean , head for Brazil , and around 30 ° S go east again . Following the
African coast southbound means upwind in the Southern hemisphere . In the Pacific ocean , the full wind circulation , which included both the trade wind
easterlies and higher - latitude Westerlies , was unknown to Europeans until Andres de Urdaneta 's voyage in 1565 . The captain of a sailing ship seeks a course
along which the winds can be expected to blow in the direction of travel . During the Age of Sail , the pattern of prevailing winds made various points of the
globe easy or difficult to access , and therefore had a direct effect on European empire - building and thus on modern political geography . For example ,
Manila galleons could not sail into the wind at all . By the 18th century the importance of the trade winds to England 's merchant fleet for crossing the
Atlantic Ocean had led both the general public and etymologists to identify the name with a later meaning of ' trade ' , `` ( foreign ) commerce '' .
</item 16>

<item 17>
North Pole
Ross Abernethy Kane Hayes Polaris Polaris C.F. Hall British Arctic Expedition HMS Alert Nares HMS Discovery Stephenson Markham Lady Franklin Bay Expedition
Greely Lockwood Brainard 1st Fram expedition Fram Nansen Johansen Sverdrup Jason Amedeo F. Cook Peary Sedov Byrd Airship Norge Amundsen Nobile Wisting Riiser -
Larsen Ellsworth Airship Italia Nautilus Wilkins ANT - 25 Chkalov Baydukov Belyakov `` North Pole '' manned drifting ice stations NP - 1 Papanin Shirshov E.
Fyodorov Krenkel NP - 36 NP - 37 Sedov Badygin Wiese USS Nautilus USS Skate Plaisted Herbert NS Arktika Barneo Arktika 2007 Mir submersibles Sagalevich
Chilingarov Iceland Greenland Pytheas Brendan Papar Vikings Naddodd Svavarsson Arnarson Norse colonization of the Americas Ulfsson Galti Erik the Red Christian
IV 's expeditions J. Hall Cunningham Lindenov C. Richardson Danish colonization Egede Scoresby Jason Nansen Sverdrup Peary Rasmussen Northwest Passage Northern
Canada Cabot G.
</item 17>

<item 18>
Cape of Good Hope
Fra Mauro puts the following inscription by the southern tip of Africa , which he names the `` Cape of Diab '' , describing the exploration by a ship from the
East around 1420 : Detail of the Fra Mauro Map describing the construction of the junks that navigate in the Indian Ocean . `` Around 1420 a ship , or junk ,
from India crossed the Sea of India towards the Island of Men and the Island of Women , off Cape Diab , between the Green Islands and the shadows . It sailed
for 40 days in a south - westerly direction without ever finding anything other than wind and water . According to these people themselves , the ship went some
2,000 miles ahead until - once favourable conditions came to an end - it turned round and sailed back to Cape Diab in 70 days '' . `` The ships called junks (
lit . `` Zonchi '' ) that navigate these seas carry four masts or more , some of which can be raised or lowered , and have 40 to 60 cabins for the merchants and
only one tiller .
</item 18>

<item 19>
North Pole
Evans Crean Lashly Filchner Australasian Antarctic Expedition SY Aurora Mawson Far Eastern Party Imperial Trans - Antarctic Expedition Endurance Ernest
Shackleton Wild James Caird Ross Sea party Mackintosh Shackleton -- Rowett Expedition Quest IPY IGY Modern research Christensen Byrd BANZARE BGLE Rymill New
Swabia Ritscher Operation Tabarin Marr Operation Highjump Captain Arturo Prat Base British Antarctic Survey Operation Windmill Ketchum Ronne Expedition F. Ronne
E. Ronne Schlossbach Operation Deep Freeze McMurdo Station Commonwealth Trans - Antarctic Expedition Hillary V. Fuchs Soviet Antarctic Expeditions 1st Somov
Klenova Mirny 2nd Tryoshnikov 3rd Tolstikov Antarctic Treaty System Transglobe Expedition Fiennes Burton Lake Vostok Kapitsa Farthest South South Pole HMS
Resolution J. Cook HMS Adventure Furneaux Weddell HMS Erebus J.C.
</item 19>

<item 20>
Sub-Saharan Africa
Monomotapa was a medieval kingdom ( c. 1250 -- 1629 ) , which existed between the Zambezi and Limpopo rivers of Southern Africa in the territory of modern - day
Zimbabwe and Mozambique . Its old capital was located at Great Zimbabwe . In 1487 , Bartolomeu Dias became the first European to reach the southernmost tip of
Africa . In 1652 , a victualling station was established at the Cape of Good Hope by Jan van Riebeeck on behalf of the Dutch East India Company . For most of
the 17th and 18th centuries , the slowly expanding settlement was a Dutch possession . Great Britain seized the Cape of Good Hope area in 1795 , ostensibly to
prevent it from falling into the hands of the French but also to use Cape Town in particular as a stop on the route to Australia and India . It was later
returned to the Dutch in 1803 , but soon afterwards the Dutch East India Company declared bankruptcy , and the British annexed the Cape Colony in 1806 . The
Zulu Kingdom was a Southern African tribal state in what is now KwaZulu - Natal in southeastern South Africa .
</item 20>
=== END ITEM id=d6987b094ce0cc53 ===

=== ITEM id=e514f4d6cb7655f3 ===
Gold sentences and facts:
Sentence 0: Leycesteria is a genus of flowering plants in the honeysuckle family Caprifoliaceae, native to temperate Asia in the Himalaya and southwestern China.
  Fact 0.0: Leycesteria is a genus of flowering plants.
  Fact 0.1: Leycesteria is in the honeysuckle family Caprifoliaceae.
  Fact 0.2: Leycesteria is native to temperate Asia in the Himalaya.
  Fact 0.3: Leycesteria is native to southwestern China.
Sentence 1: Anigozanthos is a small genus of Australian plants in the Bloodwort family Haemodoraceae.
  Fact 1.0: Anigozanthos is a small genus of Australian plants.
  Fact 1.1: Anigozanthos is in the Bloodwort family Haemodoraceae.

Retrieved items:
<item 1>
Lepidozamia
Lepidozamia is a genus of two species of cycad, both endemic to Australia.

 The name, derived from the Greek word lepidos, meaning scaly, refers to the scale-like structure of the stem and leaf bases.

 They are native to rainforest climates in eastern Queensland and eastern New South Wales.

 They have a chromosome number of 2n = 18.
</item 1>

<item 2>
Aizoaceae
Aizoaceae (the fig-marigold family) is a large family of dicotyledonous flowering plants containing 135 genera and about 1900 species.

 They are commonly known as stone plants or carpet weeds.

 They are often called vygies in South Africa and New Zealand.

 Species that resemble stones or pebbles are sometimes called mesembs.

 Several species are known as ice plants because of the glistening globular bladder cells covering their stems, fruit and leaves, "... they sparkle like ice
crystals."
</item 2>

<item 3>
Strobilanthes
Strobilanthes is a genus of about 350 species of flowering plants in the family Acanthaceae, mostly native to tropical Asia and Madagascar, but with a few
species extending north into temperate regions of Asia.

 Many species are cultivated for their 2-lipped, hooded flowers in shades of blue, pink, white and purple.

 Most are frost-tender and require protection in frost-prone areas.
</item 3>

<item 4>
Eucryphia
Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.

 Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.

 There are seven species, two in South America and five in Australia, and several named hybrids.

 They are mostly evergreen though one species ("E. glutinosa") is usually deciduous.
</item 4>

<item 5>
Forests of Australia
Australia has many forests of importance due to significant features, despite being one of the driest continents.

 Australia has approximately 123 million hectares of native forest, which represents about 16% of Australia's land area.

 The majority of Australia's trees are hardwoods, typically eucalypts, rather than softwoods like pine.

 While softwoods dominate some native forests, their total area is judged insufficient to constitute a major forest type in Australia's National Forest
Inventory.

 The Forests Australia website provides up-to-date information on Australia's forests.

 Detailed information on Australia's forests is available from Australia's State of the Forests Reports that are published every five years.
</item 5>

<item 6>
Alopecurus
Alopecurus, or foxtail grass, is a common and widespread genus of plants in the grass family.

 It is common across temperate and subtropical parts of Eurasia, northern Africa, and the Americas, as well as naturalized in Australia and on various islands.
</item 6>

<item 7>
Anigozanthos preissii
Anigozanthos preissii, the Albany cat's paw, is a herbaceous plant species in the family Haemodoraceae, endemic to Western Australia.
</item 7>

<item 8>
Lycoris radiata
Lycoris radiata, known as red spider lily, red magic lily, or equinox flower, is a plant in the amaryllis family, Amaryllidaceae, subfamily Amaryllidoideae.

 Originally from China, Korea and Nepal, it was introduced into Japan and from there to the United States and elsewhere.

 It is considered naturalized in Seychelles and in the Ryukyu Islands.

 It flowers in the late summer or autumn, often in response to heavy rainfall.

 The common name hurricane lily refers to this characteristic, as do other common names, such as resurrection lily; these may be used for the genus as a whole.
</item 8>

<item 9>
Genoplesium
Genoplesium commonly known as midge orchids, is a genus of about 50 species of flowering plants in the orchid family, Orchidaceae and is found in Australia, New
Zealand and New Caledonia.

 Midge orchids are terrestrial herbs with a single leaf at the base of the plant.

 They are similar to orchids in the genus "Prasophyllum" in that plants without flowers have a hollow, onion-like leaf.

 The flowers are small but often scented and attractive to their insect pollinators.

 There is disagreement about which species belong to this genus and some taxonomists suggest that most belong in the genus "Corunastylis".
</item 9>

<item 10>
Mulga Island
Mulga Island is a small island 3 nmi off the coast and 5 nmi northeast of Kirkby Head, Enderby Land in Antarctica.

 Plotted from air photos taken from ANARE (Australian National Antarctic Research Expeditions) aircraft in 1956.

 Mulga is the vernacular name for species of Acacia found in semi-desert areas of Australia.
</item 10>

<item 11>
Leycesteria formosa
Leycesteria formosa (Himalayan honeysuckle, flowering nutmeg, Himalaya nutmeg or pheasant berry) is a deciduous shrub in the family Caprifoliaceae, native to
the Himalaya and southwestern China.

 It is considered a noxious invasive species in Australia, New Zealand, the neighboring islands of Micronesia, and some other places.
</item 11>

<item 12>
Anigozanthos humilis
Anigozanthos humilis is a species of "Anigozanthos" in the family Haemodoraceae, known as common cat's paw or catspaw.

 This flowering perennial plant is endemic to Southwest Australia and widespread in its open forests.
</item 12>

<item 13>
Anigozanthos
Anigozanthos is a small genus of Australian plants in the Bloodwort family Haemodoraceae.

 The 11 species and several subspecies are commonly known as kangaroo paw and catspaw depending on the shape of their flowers.

 A further species, previously identified as "Anigozanthos fuliginosus" and commonly known as the black kangaroo paw, has been transferred to its own monotypic
genus and is now known as "Macropidia fuliginosa".
</item 13>

<item 14>
Xanthosoma
Xanthosoma is a genus of flowering plants in the arum family, Araceae.

 The genus is native to tropical America but widely cultivated and naturalized in other tropical regions.

 Several are grown for their starchy corms, an important food staple of tropical regions, known variously as "malanga", "otoy", "otoe", cocoyam (or new
cocoyam), "tannia", "tannier", "yautía", "macabo", "ocumo", "macal", "taioba", "dasheen", "quequisque", "ʻ ape" and (in Papua New Guinea) as Singapore taro
("taro kongkong").

 Many other species (including especially "X. roseum") are used as ornamental plants, and in popular horticultural literature are known as ‘ape or elephant ear
(from the purported resemblance of the leaf to an elephant's ear), although the latter name is sometimes also applied to members with similar appearance and
uses in the closely related genera "Caladium", "Colocasia" (i.e., taro), and "Alocasia".
</item 14>

<item 15>
Nepenthes tenax
Nepenthes tenax ( ; from Latin: "tenax" "tenacious") is a lowland species of tropical pitcher plant native to northern Queensland, Australia.

 It is the third "Nepenthes" species recorded from the continent and its second endemic species.

 "Nepenthes tenax" is closely related to the two other Australian "Nepenthes" species: "N. mirabilis" and "N. rowaniae".
</item 15>

<item 16>
Common brown leafhopper
The common brown leafhopper, "Orosius orientalis" (Matsumura) (Hemiptera: Cicadellidae) is one of the most common species of Australian leafhoppers with a very
wide host range.

 It is an important vector of several viruses and phytoplasmas worldwide.

 In Australia, phytoplasmas vectored by "O. orientalis" cause a range of economically important diseases including legume little leaf, tomato big bud, lucerne
witches broom, potato purple top wilt, Australian lucerne and is a possible vector of Australian grapevine yellows.

 "O. orientalis" also transmits Tobacco yellow dwarf virus (TYDV genus Mastrevirus, family Geminiviridae) to beans, causing bean summer death disease and to
tobacco, causing tobacco yellow dwarf disease.
</item 16>

<item 17>
Leycesteria
Leycesteria is a genus of flowering plants in the honeysuckle family Caprifoliaceae, native to temperate Asia in the Himalaya and southwestern China.
</item 17>

<item 18>
Anigozanthos flavidus
Anigozanthos flavidus is a species of plant found in Southwest Australia.

 It is member of the Haemodoraceae family.

 It is commonly known as the tall, yellow, or evergreen, kangaroo paw.

 The specific epithet, "flavidus", refers to the yellow flowers of this plant.
</item 18>

<item 19>
Australia (Gyroscope song)
"Australia" is a song by Australian rock band Gyroscope, from the album "Breed Obsession".

 It was released as the third single from their highly successful album, which peaked at number one on the Australian Albums Chart.

 The song was released to radio in May 2008, and was released as a CD single and digital download on 14 June 2008, along with two acoustic pieces.

 One of those being a live acoustic version of "Australia", the other a live acoustic cover of Chris Isaak's "Wicked Game".
</item 19>

<item 20>
Anigozanthos manglesii
Anigozanthos manglesii, commonly known as the red-and-green kangaroo paw, Mangles kangaroo paw, Kurulbrang(Noongar) is a plant species endemic to Western
Australia, and the floral emblem of that state.
</item 20>
=== END ITEM id=e514f4d6cb7655f3 ===
