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

=== ITEM id=94e8810f6b2dc74e ===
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
He served under the United Australia Party and the Liberal Party respectively . The shortest - serving Prime Minister was Frank Forde , who was appointed to the
position on 6 July 1945 after the death of John Curtin , and served until 13 July 1945 when Ben Chifley was elected leader of the Australian Labor Party .
Parties Australian Labor Party Liberal Party of Australia Australian Country Party Nationalist Party of Australia United Australia Party Commonwealth Liberal
Party National Labor Party Free Trade Party Protectionist Party No . Name ( birth -- death ) Portrait Party Term of office Electorate served Elections won
Ministry Ref Sir Edmund Barton ( 1849 -- 1920 ) Protectionist 1 January 1901 24 September 1903 Hunter , NSW , 1901 -- 1903 ( resigned ) 1901 Barton Alfred
Deakin ( 1856 -- 1919 ) Protectionist 24 September 1903 27 April 1904 Ballaarat , Vic , 1901 -- 1913 ( retired ) 1903 1st Deakin Chris Watson ( 1867 -- 1941 )
Labour 27 April 1904 18 August 1904 Bland , NSW ,
</item 1>

<item 2>
Prime Minister of Australia
Retrieved 2008 - 10 - 21 . Further reading ( edit ) Strangio , Paul ; t'Hart , Paul & Walter , James ( 2016 ) . Settling the Office : The Australian Prime
Ministership from Federation to Reconstruction . Melbourne : Melbourne University Press . ISBN 9780522868722 . Strangio , Paul ; t'Hart , Paul & Walter , James
( 2017 ) . The Pivot of Power : Australian Prime Ministers and Political Leadership , 1949 - 2016 . Melbourne : Melbourne University Press . ISBN 9780522868746
. External links ( edit ) Wikimedia Commons has media related to Prime Minister of Australia . Library resources about Prime Minister of Australia Resources in
your library Resources in other libraries Official website of the Prime Minister of Australia Department of Prime Minister and Cabinet Australia 's Prime
Ministers -- National Archives of Australia reference site and research portal Biographies of Australia 's Prime Ministers / National Museum of Australia
Classroom resources on Australian Prime Ministers Prime Ministers of Australia ( list ) Barton Deakin Watson Reid Deakin Fisher Deakin Fisher Cook Fisher Hughes
Bruce Scullin Lyons Page Menzies Fadden Curtin Forde
</item 2>

<item 3>
The portfolio is generally titled “Prime Minister,” except during the Fourth Deakin Ministry (1909–10). If the House rejects supply or passes no confidence,
convention requires the Prime Minister to advise the Governor-General to dissolve it and call an election. On a vacancy, the governing party or senior coalition
party usually chooses the successor. Exceptions included caretaker premiers Earle Page after Joseph Lyons’s death and John McEwen while the Liberal Party chose
a leader. At Federation, Lord Hopetoun
</item 3>

<item 4>
Prime Minister of Australia
The leaders of the three parties , Alfred Deakin , George Reid and Chris Watson each served as Prime Minister before losing a vote of confidence . As a result
of the Labor Party 's split over conscription , Billy Hughes and his supporters were expelled from the Labor Party in November 1916 . He subsequently continued
on as prime minister at the head of the new National Labor Party , which had only 14 members out of a total of 75 in the House of Representatives . The
Commonwealth Liberal Party -- despite still forming the Official Opposition -- provided confidence and supply until February 1917 , when the two parties agree
to merge and form the Nationalist Party . During the 1975 constitutional crisis , on 11 November 1975 , the governor - general , Sir John Kerr , dismissed the
Labor Party 's Gough Whitlam as Prime Minister . Despite Labor holding a majority in the House of Representatives , Kerr appointed the Leader of the Opposition
, Liberal leader Malcolm Fraser as caretaker Prime Minister , conditional on the passage of the Whitlam government 's Supply bills through the Senate and the
calling of an election for both houses of parliament . Fraser accepted these terms and immediately advised a double dissolution .
</item 4>

<item 5>
Prime Minister of Australia
Other commentators argue that the Governor General acted improperly in 1975 as Whitlam still retained the confidence of the House of Representatives , and there
are no generally accepted conventions to guide the use of the Governor General 's reserve powers in this circumstance. . However , there is no constitutional
requirement that the Prime Minister sit in the House of Representatives , or even be a member of the federal parliament ( subject to a constitutionally
prescribed limit of three months ) , though by convention this is always the case . The only case where a member of the Senate was appointed Prime Minister was
John Gorton , who subsequently resigned his Senate position and was elected as a member of the House of Representatives ( Senator George Pearce was acting Prime
Minister for seven months in 1916 while Billy Hughes was overseas ; and Senator Mathias Cormann acted for a few days in February 2018 while Malcolm Turnbull was
overseas ) . Malcolm Turnbull has held the office of Prime Minister since 15 September 2015 . He received his commission after replacing Tony Abbott as the
leader of the Liberal Party , the dominant party in the Coalition government , following the outcome of the September 2015 Liberal leadership ballot .
</item 5>

<item 6>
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
</item 6>

<item 7>
Prime Minister of Australia
The formal title of the portfolio has always been simply `` Prime Minister '' , except for the period of the Fourth Deakin Ministry ( June 1909 to April 1910 )
, when it was known as `` Prime Minister ( without portfolio ) '' . If a government can not get its appropriation ( budget ) legislation passed by the House of
Representatives , or the House passes a vote of `` no confidence '' in the government , the Prime Minister is bound by convention to immediately advise the
Governor - General to dissolve the House of Representatives and hold a fresh election . Following a resignation in other circumstances , or the death of a Prime
Minister , the governor - general will generally appoint as Prime Minister the person elected as leader by the governing party or , in the case of a coalition ,
the senior party in the coalition . There have been four notable exceptions to this : When Joseph Lyons , Prime Minister and leader of the United Australia
Party ( UAP ) , died suddenly in April 1939 , the governor - general , Lord Gowrie , called on Sir Earle Page to become caretaker Prime Minister . Page was the
leader of the smaller party in the governing coalition , the Country Party .
</item 7>

<item 8>
Australia’s prime ministers came from several parties, often leading coalitions. Earle Page and Arthur Fadden briefly became PM when their coalition’s larger
party lacked a leader; Fadden’s government fell after independents rejected its budget. After John Curtin died in 1945, Frank Forde served eight days before Ben
Chifley replaced him, making Forde the shortest-serving PM. Harold Holt disappeared while swimming in 1967 and was presumed dead. The roster traces Australian
leadership from Edmund Barton in
</item 8>

<item 9>
Prime Minister of Australia
NSW , since 1994 2013 Abbott 29 Malcolm Turnbull ( 1954 -- ) Liberal ( Coalition ) 15 September 2015 Incumbent Wentworth , NSW , since 2004 -- 1st Turnbull 2016
2nd Turnbull See also ( edit ) Deputy Prime Minister of Australia List of Prime Ministers of Australia List of Prime Ministers of Australia by age List of Prime
Ministers of Australia by time in office List of Prime Ministers of Australia ( graphical ) Historical rankings of Prime Ministers of Australia Prime Ministers
Avenue in Horse Chestnut Avenue in the Ballarat Botanical Gardens contains a collection of bronze busts of former Australian Prime Ministers . Spouse of the
Prime Minister of Australia Transportation of the Prime Minister of Australia List of Australian Leaders of the Opposition Prime Ministers of Queen Elizabeth II
List of Commonwealth Heads of Government List of Privy Counsellors ( 1952 -- present ) Prime Minister 's XI Notes ( edit ) ^ Jump up to : The Electoral Division
of Ballaarat was spelled with a double a until 1977 .
</item 9>

<item 10>
Prime Minister of Australia
Fraser accepted these terms and immediately advised a double dissolution . An election was called for 13 December , which the Liberal Party won in its own right
( although the Liberals governed in a coalition with the Country Party ) . Powers and role ( edit ) The first Prime Minister of Australia , Edmund Barton (
sitting second from left ) , with his Cabinet , 1901 . Most of the Prime Minister 's powers derive from being head of Government . In practice , the Federal
Executive Council will act to ratify all decisions made by the cabinet and decisions of the cabinet will always require the support of the Prime Minister . The
powers of the governor - general to grant Royal Assent to legislation , to dissolve and prorogue parliament , to call elections and to make appointments are
exercised on the advice of the Prime Minister .
</item 10>

<item 11>
Prime Minister of Australia
Only one Prime Minister who had left the Federal Parliament ever returned . Stanley Bruce was defeated in his own seat in 1929 while Prime Minister , but was
re-elected to parliament in 1931 . Other Prime Ministers were elected to parliaments other than the Australian federal parliament : Sir George Reid was elected
to the UK House of Commons ( after his term as High Commissioner to the UK ) ; and Frank Forde was re-elected to the Queensland Parliament ( after his term as
High Commissioner to Canada , and a failed attempt to re-enter the Federal Parliament ) . Privileges of office The Lodge Kirribilli House Prime Ministerial car
Official aircraft Acting and interim Prime Ministers ( edit ) From time to time Prime Ministers are required to leave the country on government business and a
deputy acts in their place during that time . In the days before jet aircraft , such absences could be for extended periods . For example , William Watt was
acting prime Minister for 16 months , from April 1918 until August 1919 , when Prime Minister Billy Hughes was away at the Paris Peace Conference , and Senator
George Pearce was acting Prime Minister for more than seven months in 1916 .
</item 11>

<item 12>
Prime Minister of Australia
NSW , 1928 -- 1931 ( defeated ) ; 1940 -- 1951 ( died ) -- 1st Chifley 1946 2nd Chifley ( 12 ) Sir Robert Menzies ( 1894 -- 1978 ) Liberal ( Coalition ) 19
December 1949 26 January 1966 Kooyong , Vic , 1934 -- 1966 ( resigned ) 1949 4th Menzies 1951 5th Menzies 1954 6th Menzies 1955 7th Menzies 1958 8th Menzies
1961 9th Menzies 1963 10th Menzies 17 Harold Holt ( 1908 -- 1967 ) Liberal ( Coalition ) 26 January 1966 19 December 1967 † Fawkner , Vic , 1935 -- 1949 Higgins
, Vic ,
</item 12>

<item 13>
Australia’s prime ministership began in 1901 and is based on convention, not explicitly defined in the Constitution. The Governor-General appoints the person
able to command House of Representatives confidence; ministers must be parliamentarians within three months. The Prime Minister leads Cabinet and government,
with The Lodge as usual residence. The material surveys leaders, powers, conventions, salaries, support and history, including brief caretaker governments,
leadership changes, the 1975 dismissal, and Harold Holt’s disappearance. Robert Men
</item 13>

<item 14>
Prime Minister of Australia
The governor - general , Lord Casey , commissioned the Leader of the Country Party , John McEwen , to form a government until the Liberal Party elected a new
leader . McEwen was Prime Minister for 23 days , until the election of ( then Senator ) John Gorton . Excluding the brief transition periods during changes of
government or leadership elections , there have only been a handful of cases where someone other than the leader of the majority party in the House of
Representatives was Prime Minister : Federation occurred on 1 January 1901 , but elections for the first parliament were not scheduled until late March . In the
interim , an unelected caretaker government was necessary . In what is now known as the Hopetoun Blunder , the governor - general , Lord Hopetoun , invited Sir
William Lyne , the premier of the most populous state , New South Wales , to form a government . Lyne was unable to do so and returned his commission in favour
of Edmund Barton , who became the first Prime Minister and led the inaugural government into and beyond the election . During the second parliament , three
parties ( Free Trade , Protectionist and Labor ) had roughly equal representation in the House of Representatives .
</item 14>

<item 15>
Prime Minister of Australia
The three youngest people when they first became Prime Minister were : Chris Watson -- 37 Stanley Bruce -- 39 Robert Menzies -- 44 The three oldest people when
they first became Prime Minister were : John McEwen -- 67 William McMahon -- 63 Malcolm Turnbull -- 60 The three youngest people to last leave the office of
Prime Minister were : Chris Watson -- 37 Arthur Fadden -- 46 years 5 months 22 days Stanley Bruce -- 46 years 6 months 7 days The three oldest people to last
leave the office of Prime Minister were : Robert Menzies -- 71 John Howard -- 68 John McEwen -- 67 List and timeline ( edit ) Main article : List of Prime
Ministers of Australia The longest - serving Prime Minister was Sir Robert Menzies , who served in office twice : from 26 April 1939 to 28 August 1941 , and
again from 19 December 1949 to 26 January 1966 . In total Robert Menzies spent 18 years , 5 months and 12 days in office . He served under the United Australia
Party and the Liberal Party respectively .
</item 15>

<item 16>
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
</item 16>

<item 17>
The Australian Prime Minister is the country’s head of government, appointed by the Governor-General by convention when able to command confidence in the House
of Representatives. The office began in 1901 with Edmund Barton; its term depends on maintaining that confidence. The article’s 2018 revision lists Malcolm
Turnbull, in office since 15 September 2015, and Deputy Prime Minister Michael McCormack. The official residence is The Lodge in Canberra, with Kirribilli House
also used. The annual salary was A
</item 17>

<item 18>
Prime Minister of Australia
NSW , 1969 -- 1996 ( resigned ) -- 1st Keating 1993 2nd Keating 25 John Howard ( 1939 -- ) Liberal ( Coalition ) 11 March 3 December 2007 Bennelong , NSW , 1974
-- 2007 ( defeated ) 1st Howard 1998 2nd Howard 2001 3rd Howard 4th Howard 26 Kevin Rudd ( 1957 -- ) Labor 3 December 2007 24 June Griffith , Qld , 1998 -- 2013
( resigned ) 2007 1st Rudd 27 Julia Gillard ( 1961 -- ) Labor 24 June 27 June 2013 Lalor , Vic , 1998 -- 2013 ( retired ) -- 1st Gillard 2nd Gillard ( 26 )
Kevin Rudd ( 1957 -- ) Labor 27 June 2013 18 September 2013 Griffith , Qld , 1998 -- 2013 ( resigned ) -- 2nd Rudd 28 Tony Abbott ( 1957 -- ) Liberal (
Coalition ) 18 September 2013 15 September 2015 Warringah ,
</item 18>

<item 19>
Prime Minister of Australia
Vic , 1934 -- 1966 ( resigned ) -- 1st Menzies 2nd Menzies 1940 3rd Menzies 13 Arthur Fadden ( 1894 -- 1973 ) Country ( Coalition ) 28 August 1941 7 October
1941 Darling Downs , Qld 1936 -- 1949 McPherson , Qld 1949 -- 1958 ( retired ) -- Fadden 14 John Curtin ( 1885 -- 1945 ) Labor 7 October 1941 5 July 1945 †
Fremantle , WA , 1928 -- 1931 ( defeated ) ; 1934 -- 1945 ( died ) -- 1st Curtin 1943 2nd Curtin 15 Frank Forde ( 1890 -- 1983 ) Labor 6 July 1945 13 July 1945
Capricornia , Qld , 1922 -- 1946 ( defeated ) -- Forde 16 Ben Chifley ( 1885 -- 1951 ) Labor 13 July 1945 19 December 1949 Macquarie , NSW ,
</item 19>

<item 20>
Prime Minister of Australia
Page was the leader of the smaller party in the governing coalition , the Country Party . He held the office for three weeks until the UAP elected a new leader
, Robert Menzies . In August 1941 Menzies resigned as Prime Minister . The UAP was so bereft of leadership at this time that the Country Party leader Arthur
Fadden was invited to become Prime Minister , although the Country Party was the smaller of the two coalition parties . The government depended on support from
two independents , who two months later voted against Fadden 's budget and brought the government down , paving the way for John Curtin to be appointed as Labor
Prime Minister . In July 1945 John Curtin died suddenly . His deputy , Frank Forde , was sworn in the next day as Prime Minister , although the Labor Party had
not had an opportunity to meet and elect a new leader . Forde served for eight days until Ben Chifley was elected leader . Chifley was then sworn in , replacing
Forde , who became Australia 's shortest - serving Prime Minister . Harold Holt disappeared while swimming on 17 December 1967 and was declared presumed dead on
19 December .
</item 20>
=== END ITEM id=94e8810f6b2dc74e ===

=== ITEM id=28fa9f6626ae759c ===
Gold sentences and facts:
Sentence 0: `` Baby , Now That I 've Found You '' ( Tony Macaulay , John MacLeod ) -- 3 : 49 ( Previously Unreleased ) `` Oh , Atlanta '' ( Mick Ralphs ) -- 4 : 41 ( Previously Unreleased ) `` Broadway '' ( Sidney & Suzanne Cox ) -- 3 : 57 ( Previously Unreleased ) `` Every Time You Say Goodbye '' ( John Pennell ) -- 3 : 13 ( From the Album `` Every Time You Say Goodbye '' by Alison Krauss & Union Station ) `` Tonight I 'll Be Lonely Too '' ( Sidney Cox ) -- 3 : 25 ( From the Album `` I 've Got That Old Feeling '' by Alison Krauss ) `` Teardrops Will Kiss the Morning Dew '' ( Paul Craft ) -- 3 : 38 ( From the Album `` Two Highways '' by Alison Krauss & Union Station ) `` Sleep On '' ( Nelson Mandrell ) -- 2 : 23 ( From the Album `` Too Late to Cry '' by Alison Krauss ) `` When God Dips His Pen of Love in My Heart '' ( Cleavant Derricks ) -- 2 : 26 ( From the Album `` Everybody 's Reaching Out for Someone '' by The Cox Family ) `` I Will '' ( John Lennon , Paul McCartney ) -- 4 : 04 ( From the Album `` Within Reach '' by Tony Furtado ) `` I Do n't Believe You 've Met My Baby '' ( Autry Inman ) -- 3 : 10 ( From the Album `` Slide Rule '' by Jerry Douglas ) `` In the Palm of Your Hand '' ( Ron Block ) -- 3 : 24 ( From the Album `` I Know Who Holds Tomorrow '' by Alison Krauss & The Cox Family ) `` When You Say Nothing at All '' ( Paul Overstreet , Don Schlitz ) -- 4 : 21 ( From the Album `` Keith Whitley : A Tribute Album '' performed by Alison Krauss & Union Station )
  Fact 0.0: 'Baby, Now That I've Found You' was written by Tony Macaulay and John MacLeod.
  Fact 0.1: 'Baby, Now That I've Found You' runs 3 minutes 49 seconds.
  Fact 0.2: 'Baby, Now That I've Found You' is previously unreleased.
  Fact 0.3: 'Oh, Atlanta' was written by Mick Ralphs.
  Fact 0.4: 'Oh, Atlanta' runs 4 minutes 41 seconds.
  Fact 0.5: 'Oh, Atlanta' is previously unreleased.
  Fact 0.6: 'Broadway' was written by Sidney & Suzanne Cox.
  Fact 0.7: 'Broadway' runs 3 minutes 57 seconds.
  Fact 0.8: 'Broadway' is previously unreleased.
  Fact 0.9: 'Every Time You Say Goodbye' was written by John Pennell.
  Fact 0.10: 'Every Time You Say Goodbye' runs 3 minutes 13 seconds.
  Fact 0.11: 'Every Time You Say Goodbye' is from the album 'Every Time You Say Goodbye' by Alison Krauss & Union Station.
  Fact 0.12: 'Tonight I'll Be Lonely Too' was written by Sidney Cox.
  Fact 0.13: 'Tonight I'll Be Lonely Too' runs 3 minutes 25 seconds.
  Fact 0.14: 'Tonight I'll Be Lonely Too' is from the album 'I've Got That Old Feeling' by Alison Krauss.
  Fact 0.15: 'Teardrops Will Kiss the Morning Dew' was written by Paul Craft.
  Fact 0.16: 'Teardrops Will Kiss the Morning Dew' runs 3 minutes 38 seconds.
  Fact 0.17: 'Teardrops Will Kiss the Morning Dew' is from the album 'Two Highways' by Alison Krauss & Union Station.
  Fact 0.18: 'Sleep On' was written by Nelson Mandrell.
  Fact 0.19: 'Sleep On' runs 2 minutes 23 seconds.
  Fact 0.20: 'Sleep On' is from the album 'Too Late to Cry' by Alison Krauss.
  Fact 0.21: 'When God Dips His Pen of Love in My Heart' was written by Cleavant Derricks.
  Fact 0.22: 'When God Dips His Pen of Love in My Heart' runs 2 minutes 26 seconds.
  Fact 0.23: 'When God Dips His Pen of Love in My Heart' is from the album 'Everybody's Reaching Out for Someone' by The Cox Family.
  Fact 0.24: 'I Will' was written by John Lennon and Paul McCartney.
  Fact 0.25: 'I Will' runs 4 minutes 4 seconds.
  Fact 0.26: 'I Will' is from the album 'Within Reach' by Tony Furtado.
  Fact 0.27: 'I Don't Believe You've Met My Baby' was written by Autry Inman.
  Fact 0.28: 'I Don't Believe You've Met My Baby' runs 3 minutes 10 seconds.
  Fact 0.29: 'I Don't Believe You've Met My Baby' is from the album 'Slide Rule' by Jerry Douglas.
  Fact 0.30: 'In the Palm of Your Hand' was written by Ron Block.
  Fact 0.31: 'In the Palm of Your Hand' runs 3 minutes 24 seconds.
  Fact 0.32: 'In the Palm of Your Hand' is from the album 'I Know Who Holds Tomorrow' by Alison Krauss & The Cox Family.
  Fact 0.33: 'When You Say Nothing at All' was written by Paul Overstreet and Don Schlitz.
  Fact 0.34: 'When You Say Nothing at All' runs 4 minutes 21 seconds.
  Fact 0.35: 'When You Say Nothing at All' is performed by Alison Krauss & Union Station on the album 'Keith Whitley: A Tribute Album'.

Retrieved items:
<item 1>
List of songs recorded by Alka Yagnik
Jo Zindagi Badal De ? `` Kyon Maang Yeh Khali Hai '' Shaan Anand Raj Anand Judaaiyaan : The Separation `` Teriaan Judaaiyaan '' Arsh Avtar Harpreet Sandhu 2009
Trump Card `` Tumhare Liye '' , `` Ek Nazar Ha Ek Nazar Mein '' Kunal Ganjawala Lalit Sen Rahbar `` Wadi - e-Ishq '' Solo Nadeem - Shravan Ada ... A Way of Life
`` Hawa Sun Hawa '' , `` Gum Sum '' , `` Milo Wahan Wahan '' Sonu Nigam , Jayachandran A.R Rahman Sanam Teri Kasam `` Itna Bhi Na Chaho Mujhe '' Solo Nadeem -
Shravan What 's Your Raashee ?
</item 1>

<item 2>
Now That I've Found You: A Collection
John MacLeod ) -- 3 : 49 ( Previously Unreleased ) `` Oh , Atlanta '' ( Mick Ralphs ) -- 4 : 41 ( Previously Unreleased ) `` Broadway '' ( Sidney & Suzanne Cox
) -- 3 : 57 ( Previously Unreleased ) `` Every Time You Say Goodbye '' ( John Pennell ) -- 3 : 13 ( From the Album `` Every Time You Say Goodbye '' by Alison
Krauss & Union Station ) `` Tonight I 'll Be Lonely Too '' ( Sidney Cox ) -- 3 : 25 ( From the Album `` I 've Got That Old Feeling '' by Alison Krauss ) ``
Teardrops Will Kiss the Morning Dew '' ( Paul Craft ) -- 3 : 38 ( From the Album `` Two Highways '' by Alison Krauss & Union Station ) `` Sleep On '' ( Nelson
Mandrell ) -- 2 : 23 ( From the Album `` Too Late to Cry '' by Alison Krauss ) `` When God Dips His Pen of Love in My Heart '' ( Cleavant Derricks ) -- 2 : 26 (
From the Album `` Everybody 's Reaching Out for Someone '' by The Cox Family ) `` I Will '' ( John Lennon ,
</item 2>

<item 3>
For What It's Worth
I Hope You Find It '' `` Take It Like a Man '' `` I Walk Alone '' Guest singles `` A Love Like Yours ( Do n't Come Knocking Everyday ) '' `` Dead Ringer for
Love '' `` I Got You Babe '' `` It Ai n't Necessarily So '' `` Love Can Build a Bridge '' `` Più che puoi '' `` Bewitched , Bothered and Bewildered '' Book
Portal Haley Reinhart Discography Videography Songs Studio albums Listen Up ! ( 2012 ) Better ( 2016 ) What 's That Sound ? ( 2017 ) EPs American Idol Season 10
Highlights : Haley Reinhart ( 2011 ) Songs `` Baby , It 's Cold Outside '' `` Free '' `` Ca n't Help Falling in Love '' `` Better '' Concert tours American
Idols LIVE !
</item 3>

<item 4>
Now That I've Found You: A Collection
Brent Truitt : Mandolin Stuart Duncan : Fiddle , Harmonica , Cymbals Adam Steffey : Mandolin & Mandola Pete Wasner : Piano Chart performance ( edit ) Album (
edit ) Chart ( 1995 ) Peak position Canadian RPM Country Albums U.S. Billboard 200 13 U.S. Billboard Top Country Albums References ( edit ) Jump up ^ Allmusic
review Jump up ^ Robert Christgau review Jump up ^ Rolling Stone review ^ Jump up to : Alison Krauss Artist Chart Position at Billboard Now That I 've Found You
for Rounder Records . Retrieved August 28 , 2010 . Alison Krauss bio for CMT.com . Retrieved June 7 , 2006 . Now That I 've Found You on Amazon . Retrieved June
7 , 2006 . Preceded by The Woman in Me by Shania Twain RPM Country Albums number - one album October 30 - November 5 ,
</item 4>

<item 5>
What Ifs
Music Canada . Retrieved February 8 , 2018 . Preceded by `` Body Like a Back Road '' by Sam Hunt Billboard Hot Country Songs number - one single October 21 --
November 11 , 2017 Succeeded by `` When It Rains It Pours '' by Luke Combs Preceded by `` All the Pretty Girls '' by Kenny Chesney Billboard Country Airplay
number - one single October 28 , 2017 Kane Brown Studio albums Kane Brown ( 2016 ) EPs Closer ( 2015 ) Chapter 1 ( 2016 ) Singles `` Do n't Go City on Me '' ``
Used to Love You Sober '' `` What Ifs '' `` Heaven '' Lauren Alaina Studio albums Wildflower Road Less Traveled EPs Lauren Alaina Singles `` Like My Mother Does
'' `` Georgia Peaches '' `` Eighteen Inches '' `` Barefoot and Buckwild '' `` Next Boyfriend '' `` Road Less Traveled '' `` Doin ' Fine '' Other singles `` My
Grown Up Christmas List '' `` What Ifs '' Retrieved from `` https://en.wikipedia.org/w/index.
</item 5>

<item 6>
What Ifs
The song was released with the album through RCA Nashville and was serviced to radio as the third single on February 6 , 2017 . Contents ( hide ) 1 Background 2
Composition 3 Commercial performance 4 Music video 5 Chart performance 5.1 Weekly charts 5.2 Year - end charts 6 Certifications and sales 7 References
Background ( edit ) The song was written by Brown with Matthew McGinn and Jordan Schmidt . The song is about a couple where the question `` what if '' is asked
repeatedly about what would happen in their relationship . It features a duet with Lauren Alaina , a school friend from Lakeview - Fort Oglethorpe High School
when he was living in Fort Oglethorpe , Georgia . According to Brown , the song was initially not intended to be a duet , he said : `` Once we decided on adding
a woman to `` What Ifs , '' I knew that I wanted Lauren to sing it , and , of course , she killed it . ''
</item 6>

<item 7>
Now That I've Found You: A Collection
Paul McCartney ) -- 4 : 04 ( From the Album `` Within Reach '' by Tony Furtado ) `` I Do n't Believe You 've Met My Baby '' ( Autry Inman ) -- 3 : 10 ( From the
Album `` Slide Rule '' by Jerry Douglas ) `` In the Palm of Your Hand '' ( Ron Block ) -- 3 : 24 ( From the Album `` I Know Who Holds Tomorrow '' by Alison
Krauss & The Cox Family ) `` When You Say Nothing at All '' ( Paul Overstreet , Don Schlitz ) -- 4 : 21 ( From the Album `` Keith Whitley : A Tribute Album ''
performed by Alison Krauss & Union Station ) Personnel ( edit ) Alison Krauss : Vocal , Fiddle , Viola Ron Block : Vocal , Acoustic & Electric Guitars , Banjo
Russ Barenberg , Mike Marshall , Scott Nygaard , Tim Stafford : Guitars Jerry Douglas : Guitars , Dobro Sam Bush , Brent Truitt : Mandolin Stuart Duncan :
Fiddle , Harmonica ,
</item 7>

<item 8>
Neil Diamond
Rock and Roll Hall of Fame . ( hide ) Neil Diamond Studio albums The Feel of Neil Diamond Just for You Velvet Gloves and Spit Brother Love 's Travelling
Salvation Show Touching You , Touching Me Tap Root Manuscript Stones Moods Serenade Beautiful Noise I 'm Glad You 're Here with Me Tonight You Do n't Bring Me
Flowers September Morn On the Way to the Sky Heartlight Primitive Headed for the Future The Best Years of Our Lives Lovescape The Christmas Album Up on the Roof
: Songs from the Brill Building The Christmas Album , Volume II Tennessee Moon The Movie Album : As Time Goes By Three Chord Opera 12 Songs Home Before Dark A
Cherry Cherry Christmas Dreams Melody Road Acoustic Christmas Soundtrack albums Jonathan Livingston Seagull The Jazz Singer Live albums Gold : Recorded Live at
the Troubadour Hot August Night Love at the Greek Hot August Night II Live in America Stages : Performances 1970 -- 2002 Hot August Night / NYC Compilation
albums Neil Diamond 's Greatest Hits Shilo Do It ! Double Gold Rainbow His 12 Greatest Hits And the Singer Sings His Song Early Classics 12 Greatest Hits , Vol.
</item 8>

<item 9>
Now That I've Found You: A Collection
It is a retrospective of the early part of Krauss ' recording career . It includes songs that appeared on her solo albums , albums by Alison Krauss & Union
Station , and some that appeared on an album by Alison Krauss & the Cox Family . It also contains some new material . The album features the hit country single
`` When You Say Nothing at All '' , sold over two million copies earning double platinum RIAA certification . The title single `` Baby , Now That I 've Found
You '' won the Grammy Award for Best Female Country Vocal Performance and `` When You Say Nothing at All '' was named Single of the Year by the Country Music
Association . Contents ( hide ) 1 Track listing 2 Personnel 3 Chart performance 3.1 Album 4 References Track listing ( edit ) `` Baby , Now That I 've Found You
'' ( Tony Macaulay , John MacLeod ) -- 3 : 49 ( Previously Unreleased ) `` Oh ,
</item 9>

<item 10>
What Ifs
It features Brown and his duet partner Lauren Alaina singing along the coast . It was released on May 14 , 2017 . An earlier lyric video was first released on
May 4 , 2017 , and shows Brown and Alaina cruising down a road . Chart performance ( edit ) Weekly charts ( edit ) Chart ( 2017 ) Peak position Canada (
Canadian Hot 100 ) 45 Canada Country ( Billboard ) US Billboard Hot 100 26 US Country Airplay ( Billboard ) US Hot Country Songs ( Billboard ) Year - end charts
( edit ) Chart ( 2017 ) Position US Billboard Country Airplay 7 US Billboard Hot Country Songs US Billboard Hot 100 72 Certifications and sales ( edit ) Region
Certification Certified units / Sales Canada ( Music Canada ) Platinum 80,000 United States ( RIAA ) Platinum 679,000 sales figures based on certification alone
shipments figures based on certification alone References ( edit ) Jump up ^ Dukes , Billy ( January 24 , 2017 ) . `` Kane Brown ( Feat . Lauren Alaina ) , '
What Ifs ' ( Listen ) '' . Taste of Country .
</item 10>

<item 11>
What Ifs
What Ifs - wikipedia What Ifs Jump to : navigation , search `` What Ifs '' Single by Kane Brown featuring Lauren Alaina from the album Kane Brown Released
February 6 , 2017 ( 2017 - 02 - 06 ) Format Digital download Genre Country Length 3 : 08 Label RCA Nashville Songwriter ( s ) Kane Brown Matthew McGinn Jordan
Schmidt Producer ( s ) Dann Huff Kane Brown singles chronology `` Thunder in the Rain '' ( 2016 ) `` What Ifs '' ( 2017 ) `` Heaven '' ( 2017 ) `` Thunder in
the Rain '' ( 2016 ) `` What Ifs '' ( 2017 ) `` Heaven '' ( 2017 ) Lauren Alaina singles chronology `` Road Less Traveled '' ( 2016 ) Road Less Traveled 2016 ``
What Ifs '' ( 2017 ) What Ifs2017 `` Doin ' Fine '' ( 2017 ) Doin ' Fine 2017 `` What Ifs '' is a song recorded by American country music singer Kane Brown
featuring Lauren Alaina for his self - titled debut album .
</item 11>

<item 12>
Sgt. Pepper's Lonely Hearts Club Band
) How to Dismantle an Atomic Bomb -- U2 ( 2006 ) Taking the Long Way -- Dixie Chicks ( 2007 ) River : The Joni Letters -- Herbie Hancock ( 2008 ) Raising Sand
-- Robert Plant & Alison Krauss ( 2009 ) Fearless -- Taylor Swift ( 2010 ) The Suburbs -- Arcade Fire ( 2011 ) 21 -- Adele ( 2012 ) Babel -- Mumford & Sons (
2013 ) Random Access Memories -- Daft Punk ( 2014 ) Morning Phase -- Beck ( 2015 ) 1989 -- Taylor Swift ( 2016 ) 25 -- Adele ( 2017 ) 24K Magic -- Bruno Mars (
2018 ) UK best - selling albums ( by year ) ( 1956 -- 1969 ) 1956 : Carousel ( original soundtrack ) 1957 : The King and I ( original soundtrack ) 1958 : My
Fair Lady ( Broadway cast recording ) 1959 : South Pacific ( original soundtrack ) 1960 : South Pacific ( original soundtrack ) 1961 : G.I.
</item 12>

<item 13>
Now That I've Found You: A Collection
1995 Succeeded by Starting Over by Reba McEntire ( hide ) Alison Krauss & Union Station Alison Krauss Barry Bales Ron Block Jerry Douglas Dan Tyminski John
Pennell Jeff White Brent Truitt Mike Harman Adam Steffey Tim Stafford Studio albums Different Strokes Too Late to Cry Two Highways I 've Got That Old Feeling
Every Time You Say Goodbye I Know Who Holds Tomorrow So Long So Wrong Forget About It New Favorite Lonely Runs Both Ways Paper Airplane Windy City Compilation
albums Now That I 've Found You : A Collection Live A Hundred Miles or More : A Collection Essential Alison Krauss With Robert Plant Raising Sand Singles ``
When You Say Nothing at All '' `` Baby Now That I 've Found You '' `` Baby Mine '' `` The Lucky One '' `` Missing You '' `` Please Read the Letter '' `` Rich
Woman '' Featured singles `` Teach Your Children '' `` Somewhere in the Vicinity of the Heart '' `` It 's Not Over '' `` Buy Me a Rose '' `` Whiskey Lullaby ''
Related articles Discography Awards and nominations Alison Brown Robert Plant Viktor Krauss Up !
</item 13>

<item 14>
In the Pines
Another version appears on New York to London ( 2002 ) . R. Crumb performed the song in Hamburg , Germany in 2003 . The only known release is on R. Crumb 's
Music Sampler , included with the R. Crumb Handbook . ( Smog ) 's version appears on his 2005 album A River Ai n't Too Much to Love . Ralph Stanley and Jimmy
Martin 's version appears on their album First Time Together , released in 2005 . Jack Rose 's version appears on his 2010 EP Ragged and Right . Laura Gibson 's
version appears as a b - side on her single La Grande Kid Cudi and Dot da Genius , known collectively as WZRD , recorded a rendition on their eponymous 2012
album . My Own Private Alaska on the album `` Amen '' ( 2010 ) . Joe Banfi `` Where Did You Sleep Last Night ? '' on the EP `` Iron '' in 2012 Brad Paisley
contributed a version of the song to the Orthophonic Joy collection released in 2015 . Loretta Lynn recorded a cover for her 2016 album Full Circle .
</item 14>

<item 15>
What Ifs
The song is the first No. 1 on the chart for both Brown and Alaina . The following week , for charts dated October 28 , 2017 , `` What Ifs '' stayed at number
one , as well as topping the Country Airplay and Country Streaming Songs charts . Together with the release of the deluxe edition of the album which also
reached number on Top Country Albums , and another number one for a new track `` Heaven '' on digital sales , Brown became the first artist to have simultaneous
number ones on all five main country charts . The song was certified Platinum by the RIAA on October 2 , 2017 . It was the third most - consumed country song of
2017 , with 1,551,000 including streams ( 599,000 in pure sale ) sold in the year . It has sold 679,000 copies in the US as of March 2018 . Music video ( edit )
The official music video for the song was directed by P.R. Brown and produced by Steve Lamar . The video was filmed along the Californian coast at The Inn at
Newport Ranch , a resort and cattle ranch to the north of San Francisco .
</item 15>

<item 16>
List of songs recorded by Alka Yagnik
Kavita Krishnamurthy , Shaan , Sukhwinder Singh , Mohit Chauhan Amit Trivedi 2012 Its Rocking - Dard - E-Disco `` Mohabbath '' Zubeen Garg Bappi Lahiri Return
of aashiqui `` Dil ro raha hay mera , Tod ker mere dil ko , Zara dheere se dil mein ana '' Udit Narayan , Kumar Sanu Various Rajnigandha ( Ghazal ) `` Kya
Pukarein Tumhein '' , `` Kya Kahein Hum Tumhein '' , `` Rajnigandha Si Mehki '' Hariharan , Ustad Rashid Khan Sudeep Banerjee Rang ( Album ) `` Hawa Ne Yeh
Paigam '' Solo Nadeem - Shravan 2011 Kya Yahi Sach Hai `` ' Udakae Mujhko Ye Hawaein ' '' Solo Nirmal Augustaya Shivam `` Kyun Ye Nazrein Hain Gumsum '' , ``
Khoye Se Hum Khoye Se Tum '' Solo ,
</item 16>

<item 17>
For What It's Worth
If I Could Turn Back Time '' `` Just Like Jesse James '' 1990s `` Heart of Stone '' `` You Would n't Know Love '' `` Baby I 'm Yours '' `` The Shoop Shoop Song
( It 's in His Kiss ) '' `` Love and Understanding '' `` Save Up All Your Tears '' `` Love Hurts '' `` Could 've Been You '' `` When Lovers Become Strangers ''
`` Oh No Not My Baby '' `` Whenever You 're Near '' `` Many Rivers to Cross '' `` Walking in Memphis '' `` One by One '' `` Not Enough Love in the World '' ``
The Sun Ai n't Gonna Shine Anymore '' `` Paradise Is Here '' `` Believe '' `` Strong Enough '' `` All or Nothing '' `` Dov'è l'amore '' 2000s `` The Music 's No
Good Without You '' `` Song for the Lonely '' `` Alive Again '' `` A Different Kind of Love Song '' `` When the Money 's Gone '' `` Love One Another '' 2010s ``
You Have n't Seen the Last of Me '' `` Woman 's World '' `` I Hope You Find It '' `` Take It Like a Man '' `` I Walk Alone '' Guest singles
</item 17>

<item 18>
Now That I've Found You: A Collection
Close and Personal Retrieved from `` https://en.wikipedia.org/w/index.php?title=Now_That_I%27ve_Found_You:_A_Collection&oldid=808197945 '' Categories : 1995
compilation albums Alison Krauss & Union Station albums Rounder Records compilation albums Hidden categories : Articles with hAudio microformats Music infoboxes
with deprecated parameters Talk Contents About Wikipedia Add links This page was last edited on 1 November 2017 , at 13 : 34 . About Wikipedia
</item 18>

<item 19>
Lord Have Mercy on the Working Man
Dying '' T-R-O-U-B-L-E `` Lord Have Mercy on the Working Man '' `` Can I Trust You with My Heart '' `` T-R-O-U-B-L-E '' `` Looking Out for Number One '' ``
Worth Every Mile '' Ten Feet Tall and Bulletproof `` Foolish Pride '' `` Ten Feet Tall and Bulletproof '' `` Between an Old Memory and Me '' `` Tell Me I Was
Dreaming '' Greatest Hits : From the Beginning `` Sometimes She Forgets '' `` Only You ( And You Alone ) '' The Restless Kind `` More Than You 'll Ever Know ''
`` Where Corn Do n't Grow '' `` She 's Going Home with Me '' `` Helping Me Get Over You '' ( With Lari White ) `` Still in Love with You '' No More Looking over
My Shoulder `` If I Lost You '' `` No More Looking Over My Shoulder '' `` Start the Car '' Down the Road I Go `` Best of Intentions '' `` It 's a Great Day to
Be Alive '' `` Love of a Woman '' `` Modern Day Bonnie and Clyde '' Strong Enough `` Strong Enough to Be Your Man '' `` Country Ai n't Country '' My Honky Tonk
History `` The Girl 's Gone Wild '' ``
</item 19>

<item 20>
Now That I've Found You: A Collection
Now That I 've Found You : a Collection - wikipedia Now That I 've Found You : a Collection Jump to : navigation , search Now That I 've Found You : A
Collection Compilation album by Alison Krauss Released February 7 , 1995 Genre Bluegrass / Country Length 42 : 31 Label Rounder Producer Alison Krauss & Union
Station Alison Krauss chronology I Know Who Holds Tomorrow ( 1994 ) I Know Who Holds Tomorrow 1994 Now That I 've Found You : A Collection ( 1995 ) So Long So
Wrong ( 1997 ) So Long So Wrong 1997 Singles from Now That I 've Found You : A Collection `` Baby , Now That I 've Found You '' Released : 1995 `` Oh , Atlanta
'' Released : 1995 Professional ratings Review scores Source Rating Allmusic Robert Christgau A − Rolling Stone Now That I 've Found You : A Collection is an
album by Alison Krauss , released February 7 , 1995 . It is a retrospective of the early part of Krauss ' recording career .
</item 20>
=== END ITEM id=28fa9f6626ae759c ===

=== ITEM id=28106a9e9e2ccfa3 ===
Gold sentences and facts:
Sentence 0: McFarland, USA (also known as McFarland) is a 2015 American sports drama film directed by Niki Caro, produced by Mark Ciardi and Gordon Gray, written by Christopher Cleveland, Bettina Gilois and Grant Thompson with music composed by Antônio Pinto.
  Fact 0.0: McFarland, USA is also known as McFarland.
  Fact 0.1: McFarland, USA is a 2015 American sports drama film.
  Fact 0.2: McFarland, USA was directed by Niki Caro.
  Fact 0.3: McFarland, USA was produced by Mark Ciardi.
  Fact 0.4: McFarland, USA was produced by Gordon Gray.
  Fact 0.5: McFarland, USA was written by Christopher Cleveland.
  Fact 0.6: McFarland, USA was written by Bettina Gilois.
  Fact 0.7: McFarland, USA was written by Grant Thompson.
  Fact 0.8: McFarland, USA has music composed by Antônio Pinto.
Sentence 1: The Black Hole is a 1979 American science fiction film directed by Gary Nelson and produced by Walt Disney Productions.
  Fact 1.0: The Black Hole is a 1979 American science fiction film.
  Fact 1.1: The Black Hole was directed by Gary Nelson.
  Fact 1.2: The Black Hole was produced by Walt Disney Productions.

Retrieved items:
<item 1>
The entries cover documentaries on Boston hardcore (All Ages, 2012), punk (Punk’s Not Dead, 2007; American Hardcore, 2006), bipolar disorder, artistic aging,
slavery, archaeology, bookstores, and Charles Bukowski; plus Barbara Hammer’s autobiographical Tender Fictions. Fiction films include Bakshi’s acclaimed X-rated
Heavy Traffic, Heavyweights, several American Pie and Bring It On sequels, Schrader’s Hardcore, Blue Collar, and The
</item 1>

<item 2>
List of American films of 2004
A list of American films released in 2004. "

Million Dollar Baby" won the 2004 Academy Award for Best Picture and "Crash" won the 2005 Academy Award for Best Picture. "

The Aviator" won the BAFTA Award for Best Film and the Golden Globe Award for Best Motion Picture – Drama. "

Sideways" won the Golden Globe Award for Best Motion Picture – Musical or Comedy and the Satellite Award for Best Film – Musical or Comedy. "

Hotel Rwanda" won the Satellite Award for Best Film – Drama.
</item 2>

<item 3>
Race to Nowhere
Race to Nowhere is a 2009 documentary film written by Maimone Attia and directed by Vicki Abeles and Jessica Congdon.
</item 3>

<item 4>
Full Metal Jacket
Full Metal Jacket is a 1987 British-American war film directed and produced by Stanley Kubrick.

 The screenplay by Kubrick, Michael Herr, and Gustav Hasford was based on Hasford's novel "The Short-Timers" (1979).

 Its storyline follows a platoon of U.S. Marines through their training, primarily focusing on two privates, Joker and Pyle, who struggle to get through camp
under their foul-mouthed drill instructor, Gunnery Sergeant Hartman, and the experiences of two of the platoon's Marines in the Tet Offensive during the Vietnam
War.

 The film's title refers to the full metal jacket bullet used by soldiers.

 The film was released in the United States on June 26, 1987.
</item 4>

<item 5>
A broad film, television, documentary, and industry collection spans silent-era cinema through 2010, covering action, comedy, drama, horror, musicals, noir, and
more. Highlights include *The Razor’s Edge*, *The Little Foxes*, *Die Hard*, *Unbreakable*, *Signs*, *The Straight Story*, *West Side Story*, and *Rogue One*.
Documentaries address music, war, politics, disability, and culture. Profiles feature Bruce Willis, David
</item 5>

<item 6>
Remember the Titans
Remember the Titans is a 2000 American sports film produced by Jerry Bruckheimer and directed by Boaz Yakin.

 The screenplay, written by Gregory Allen Howard, is based on the true story of African-American coach Herman Boone, portrayed by Denzel Washington, and his
attempt to integrate the T. C. Williams High School football team in Alexandria, Virginia, in 1971.

 Will Patton portrays Bill Yoast, Boone's assistant coach.

 Real-life athletes Gerry Bertier and Julius Campbell are portrayed by Ryan Hurst and Wood Harris, respectively.
</item 6>

<item 7>
Mediastan
Mediastan is a 2013 documentary film about the 2010 United States diplomatic cables leak, directed by Johannes Wahlström and produced by Julian Assange, Rebecca
O'Brien and Lauren Dark.
</item 7>

<item 8>
The entries cover films across action, comedy, romance, horror, and drama. Bruce Willis stars in titles including *Last Man Standing* (a credited *Yojimbo*
remake), *Unbreakable*, *Signs*, and *Die Hard with a Vengeance*. Shyamalan’s *Signs* explores faith and alien encounters; *Unbreakable* launches a superhero
trilogy. Other highlights include *The Whole Nine Yards*, *Striking Distance*, *Mercury Rising
</item 8>

<item 9>
McFarland, USA
McFarland, USA (also known as McFarland) is a 2015 American sports drama film directed by Niki Caro, produced by Mark Ciardi and Gordon Gray, written by
Christopher Cleveland, Bettina Gilois and Grant Thompson with music composed by Antônio Pinto.

 The film was co-produced by Walt Disney Pictures and Mayhem Pictures.

 Based on the true story of a 1987 cross country team from a mainly Latino high school in McFarland, California, the film stars Kevin Costner as Jim White, the
school's coach, who leads the team to win a state championship.

 The film also stars Maria Bello and Morgan Saylor.
</item 9>

<item 10>
The entries profile filmmakers, producers, performers, and artists: Tim Bedore is a Chicago-born comedian; Rogue One (2016) depicts rebels stealing Death Star
plans; Frederick K. Keller, Peter Guber, Baltasar Kormákur, Steve Rash, Jonathan Kaplan, Kurt Voss, Jim Sharman, Barry Sandler, and Howard Rosenman are
directors or producers. Other highlights include Titan A.E.’s commercial failure; Vito Russo’s documentary; Scott Free’s founding by the
</item 10>

<item 11>
Signs (film)
Signs is a 2002 American science fiction horror film written and directed by M. Night Shyamalan and executive produced by Shyamalan, Frank Marshall, Kathleen
Kennedy and Sam Mercer.

 A joint collective effort to commit to the film's production was made by Blinding Edge Pictures and The Kennedy/Marshall Company.

 It was commercially distributed by Touchstone Pictures theatrically, and by Touchstone Home Entertainment in home media format.

 Its story focuses on a former Episcopal priest named Graham Hess, played by Mel Gibson, who discovers a series of crop circles in his cornfield.

 Hess slowly discovers that the phenomena are a result of extraterrestrial life.

 It also stars Joaquin Phoenix, Rory Culkin, and Abigail Breslin.

 "Signs" explores faith, kinship, and extraterrestrials.
</item 11>

<item 12>
The Black Hole
The Black Hole is a 1979 American science fiction film directed by Gary Nelson and produced by Walt Disney Productions.

 The film stars Maximilian Schell, Robert Forster, Joseph Bottoms, Yvette Mimieux, Anthony Perkins, and Ernest Borgnine, while the voices of the main robot
characters are provided by Roddy McDowall and Slim Pickens (both unbilled).

 The music for the film was composed by John Barry.

 It was the first film from Walt Disney Productions to receive a PG rating.

 The film was released on December 18, 1979 in the United Kingdom and on December 21, 1979 in the United States.
</item 12>

<item 13>
The material surveys sports figures, teams, venues and milestones across basketball, baseball, hockey and football. Highlights include Iona’s MAAC success under
Tim Cluess, Georgia Southern’s championships, the NHL’s history and notable Stanley Cup finals, and football records such as Eric Dickerson’s 2,105-yard season
and Philadelphia’s 2010 comeback over the Giants. It also profiles coaches and athletes including David Hobbs, Jack Kaiser, Mario Lemieux, Damon Allen and
Sylvester Croom.
</item 13>

<item 14>
List of accolades received by The Hurt Locker
"The Hurt Locker" is a 2009 Iraq War film written by Mark Boal and directed by Kathryn Bigelow.

 The film premiered on September 4, 2008 at the 65th Venice International Film Festival, where it competed with "The Wrestler" for the Golden Lion award.

 It was released in Italy by Warner Bros.

 Pictures on October 10, 2008.

 Following a showing at the 33rd Toronto International Film Festival, Summit Entertainment picked the film up for distribution in the United States.

 "The Hurt Locker" was released in the United States on June 26, 2009, with a limited release at four theaters in Los Angeles and New York City.

 The film grossed over $145,000 on its opening weekend, averaging around $36,000 per theater.

 The following weekend, beginning July 3, the film grossed over $131,000 at nine theaters.

 It held the highest per-screen average of any movie playing theatrically in the United States for the first two weeks of its release, gradually moving into the
top 20 chart.

 Summit Entertainment then released "The Hurt Locker" to more screens.
</item 14>

<item 15>
The entries cover diverse films and careers: crime drama *Deadfall* and its *Arsenal* follow-up; *Rogue One*’s rebels stealing Death Star plans; Mel Gibson,
Nicolas Cage, James Garner and Tom Cruise filmographies; Everest disaster drama *Everest*; integration-themed sports films *Remember the Titans* and *McFarland,
USA*; acclaimed *True Grit* and *The Hurt Locker*; espionage film *The Ipcress File*; Vietnam
</item 15>

<item 16>
Kathryn Bigelow
Kathryn Ann Bigelow ( ; born November 27, 1951) is an American director, producer, and writer.

 Her films include the vampire Western horror film "Near Dark" (1987), the action crime film "Point Break" (1991), the science fiction action thriller "Strange
Days" (1995), the mystery thriller "The Weight of Water" (2000), the submarine thriller "" (2002), the war film "The Hurt Locker" (2008), the action thriller
war film "Zero Dark Thirty" (2012), the short film "Last Days" (2014), and the period crime drama "Detroit" (2017).

 "The Hurt Locker" won the 2009 Academy Award for Best Picture and the BAFTA Award for Best Film, and was nominated for the 2010 Golden Globe Award for Best
Drama.

 She has also acted as producer and writer for many of her films.
</item 16>

<item 17>
Million Dollar Arm
Million Dollar Arm is a 2014 American biographical sports drama film directed by Craig Gillespie and produced by Walt Disney Pictures from a screenplay written
by Thomas McCarthy.

 The film is based on the true story of baseball pitchers Rinku Singh and Dinesh Patel who were discovered by sports agent J. B. Bernstein after winning a
reality show competition.
</item 17>

<item 18>
Aliens of the Deep
Aliens of the Deep is a 2005 documentary film, directed in part by James Cameron alongside fellow cameraman and friend Steven Quale, who would go on to direct
"Final Destination 5" six years later, and filmed in the IMAX 3D format.

 It was produced by Walden Media and Walt Disney Pictures.

 Cameron teams with NASA scientists to explore the Mid-Ocean Ridges, submerged chains of mountains in the Atlantic and Pacific oceans that are home to some of
the planet's more unusual forms of life.
</item 18>

<item 19>
Dangal (film)
Dangal (English: "Wrestling competition" ) is a 2016 Indian Hindi-language biographical sports drama film loosely based on the story of Mahavir Singh Phogat, an
amateur wrestler, who trains his daughters Geeta Phogat and Babita Kumari to be world-class wrestlers.

 It was directed by Nitesh Tiwari.

 Produced by Walt Disney Pictures, Aamir Khan Productions and UTV Motion Pictures, it stars Aamir Khan as the father.

 Both daughters go on to win medals at the 2010 Commonwealth Games.

 Babita won a silver medal at the Games, in the 51 kg class and gold at the 2014 Glasgow Games in the 55 kg class.

 In 2012, Geeta became the first Indian female wrestler to qualify for the Olympics.

 Mahavir's efforts inspired dozens of Indian women to take to wrestling.

 Fatima Sana Shaikh and Sanya Malhotra play the older selves of the sisters while Sakshi Tanwar plays their mother and Aparshakti Khurana, their cousin.
</item 19>

<item 20>
Steve McQueen (director)
Steven Rodney "Steve" McQueen (born 9 October 1969) is an English film director, producer, screenwriter, and video artist.

 For his 2013 film, "12 Years a Slave", a historical drama adaptation of an 1853 slave narrative memoir, he won an Academy Award, BAFTA Award for Best Film, and
Golden Globe Award for Best Motion Picture – Drama, as a producer, and he also received the award for Best Director from the New York Film Critics Circle.

 McQueen is the first black filmmaker to win an Academy Award for Best Picture.

 McQueen is known for his collaborations with actor Michael Fassbender, who has starred in all three of McQueen's feature films as of 2014.

 McQueen's other feature films are "Hunger" (2008), a historical drama about the 1981 Irish hunger strike, and "Shame" (2011), a drama about an executive
struggling with sex addiction.
</item 20>
=== END ITEM id=28106a9e9e2ccfa3 ===

=== ITEM id=39a1693b7da4c8fb ===
Gold sentences and facts:
Sentence 0: The Shame of a City is a 2006 feature-length documentary, which premiered at the Philadelphia Film Festival.
  Fact 0.0: The Shame of a City is a 2006 feature-length documentary.
  Fact 0.1: The Shame of a City premiered at the Philadelphia Film Festival.
Sentence 1: Unchained Memories is a 2003 documentary film about the stories of former slaves interviewed during the 1930s as part of the Federal Writers' Project and preserved in the WPA Slave Narrative Collection.
  Fact 1.0: Unchained Memories is a 2003 documentary film.
  Fact 1.1: Unchained Memories is about the stories of former slaves.
  Fact 1.2: The former slaves were interviewed during the 1930s.
  Fact 1.3: The interviews were part of the Federal Writers' Project.
  Fact 1.4: The stories are preserved in the WPA Slave Narrative Collection.

Retrieved items:
<item 1>
The Celluloid Closet
The Celluloid Closet is a 1995 American documentary film directed and written by Rob Epstein and Jeffrey Friedman.

 The film is based on Vito Russo's book of the same name first published in 1981 and on lecture and film clip presentations he gave in 1972–1982.

 Russo had researched the history of how motion pictures, especially Hollywood films, had portrayed gay, lesbian, bisexual and transgender characters.
</item 1>

<item 2>
Naked City (TV series)
Naked City is a police drama series from Screen Gems which was broadcast from 1958 to 1959 and from 1960 to 1963 on the ABC television network.

 It was inspired by the 1948 motion picture "The Naked City" and mimics its dramatic "semi-documentary" format.

 As in the film, each episode concluded with a narrator intoning the iconic line: "There are eight million stories in the naked city.

 This has been one of them."
</item 2>

<item 3>
Romance of Celluloid
The Romance of Celluloid is a 1937 short black and white documentary film, narrated by Frank Whitbeck, which goes behind the scenes to look at the manufacture
of film and the making of motion pictures.

 The film was the first of the studio's "Romance of Celluloid" series, which also included;
</item 3>

<item 4>
In the Shadow of the Palms
In the Shadow of the Palms (2005) is a documentary produced and directed by the Australian filmmaker Wayne Coles-Janess.

 He filmed it in Iraq prior to, during and after the fall of Saddam Hussein after the United States invasion of 2003.

 An Arab-language film, it documents the changes in Iraqi society and the lives of ordinary Iraqis by focusing on a cross-section of individuals.
</item 4>

<item 5>
Hoodlum (film)
Hoodlum is a 1997 American crime drama film that gives a fictionalized account of the gang war between the Italian/Jewish mafia alliance and the Black gangsters
of Harlem that took place in the late 1920s and early 1930s.

 The film concentrated on Ellsworth "Bumpy" Johnson (Laurence Fishburne), Dutch Schultz (Tim Roth), and Lucky Luciano (Andy García).
</item 5>

<item 6>
The Great War (documentary)
The Great War is a 26-episode documentary series from 1964 on the First World War.

 The documentary was a co-production of the Imperial War Museum, the British Broadcasting Corporation, the Canadian Broadcasting Corporation and the Australian
Broadcasting Commission.

 The narrator was Michael Redgrave, with readings by Marius Goring, Ralph Richardson, Cyril Luckham, Sebastian Shaw and Emlyn Williams.

 Each episode is  40 minutes long.
</item 6>

<item 7>
Juliet Weber
Juliet Weber is a producer, director, writer, and an editor for the film industry.

 She co-produced films such as Fastpitch (2000) and Unchained Memories (2003).
</item 7>

<item 8>
First Kill
First Kill is a 2001 Dutch documentary film that revolves around the psychology of war.

 Important turning points in the Vietnam War are used to illustrate the effect of war on body and mind.

 The documentary consists of interviews with Michael Herr and several Vietnam veterans.

 The depth of the interviews provides insight into the feelings that accompany violence, fear, hate, seduction and pleasure.
</item 8>

<item 9>
The Big House (1930 film)
The Big House is a 1930 American Pre-Code crime drama film directed by George W. Hill, released by Metro-Goldwyn-Mayer, and starring Chester Morris, Wallace
Beery, Lewis Stone and Robert Montgomery.

 The supporting cast features Leila Hyams, George F. Marion, J. C. Nugent, Karl Dane and Tom Kennedy.

 The story and dialogue were written by Frances Marion, with additional dialogue by Joe Farnham and Martin Flavin.

 The story was inspired by a spate of prison riots in 1929 and resulting federal investigation.

 In response, George Hill wrote a twenty-seven page story treatment called "The Reign of Terror: A Story of Crime and Punishment".

 Irving Thalberg gave the go ahead for the screenplay and assigned Frances Marion to work with George Hill.
</item 9>

<item 10>
Vito (film)
Vito is a 2011 documentary produced and directed by Jeffrey Schwarz of the Los Angeles-based production company Automat Pictures.

 The film documents the life of Vito Russo, gay activist, film scholar, and author of "The Celluloid Closet".
</item 10>

<item 11>
Beautiful Darling
Beautiful Darling: The Life and Times of Candy Darling, Andy Warhol Superstar is a 2010 feature-length documentary film about Candy Darling, the transgender
pioneer, actress and Andy Warhol Superstar.

 The film was written and directed by James Rasin and features Chloë Sevigny as "the voice of Candy Darling", reading from Candy's private diaries and letters.

 Patton Oswalt voices Andy Warhol and Truman Capote.

 Louis Durra composed the score.
</item 11>

<item 12>
A Summer in the Cage
A Summer in the Cage is a 2007 documentary film about a man's experiences with bipolar disorder.

 The film follows the filmmaker's friend Sam and features an interview with mental health scholar Kay Redfield Jamison.

 It was directed by Benjamin Selkow.

 The documentary debuted on the Sundance Channel in 2007.
</item 12>

<item 13>
American Hardcore (film)
American Hardcore: The History of American Punk Rock 1980-1986 is a documentary directed by Paul Rachman and written by Steven Blush.

 It is based on the book "" also written by Blush.

 It was released on September 22, 2006 on a limited basis.

 The film features some early pioneers of the hardcore punk music scene including Bad Brains, Black Flag, D.O.A., Minor Threat, Minutemen, SSD, and others.

 It was released on DVD by Sony Pictures Home Entertainment on February 20, 2007.
</item 13>

<item 14>
Mayor of the Sunset Strip
Mayor of the Sunset Strip is a 2003 documentary film on the life of Rodney Bingenheimer directed by George Hickenlooper, and produced by Chris Carter.

 In 2011, Craig Hlavaty of the "Houston Press" named "Mayor of the Sunset Strip" at number eight on the paper's list of "The 31 Best Music Documentaries of All
Time".

 The film won the Best Documentary Feature at the 2004 Santa Barbara International Film Festival.
</item 14>

<item 15>
Town Without Pity
Town Without Pity (German: Stadt ohne Mitleid) is a 1961 American, Swiss, and West German international co-production drama film directed by Gottfried
Reinhardt.

 Produced by The Mirisch Corporation, the film stars Kirk Douglas, Christine Kaufmann, and E. G. Marshall.

 Coincidentally, this movie came out the same year that John A. Bennett, to this day the last man executed by the U.S. Army, was hanged for raping an
11-year-old girl.
</item 15>

<item 16>
Hangman's Graveyard
Hangman's Graveyard is a Canadian documentary film which was originally broadcast in Canada on History Television on December 6, 2009.

 A work-in-progress screening of the film was presented at the Ontario Archaeological Society’s 36th annual symposium and as the opening film of DocFest
Stratford in October 2009.

 The film follows an archaeological investigation at Toronto's old Don Jail beginning in September 2007.

 The archaeologists uncovered a cemetery behind the jail and began a process of identifying the remains.

 In total, 15 bodies were found, and all are thought to be remains of executed inmates.

 The archaeological team is led by Dr. Ronald Williamson of Archaeological Services Inc. Produced by Canada's Ballinran Productions, the company behind the
Gemini and IFTA nominated documentary "Death or Canada", the film follows the lives of three men found in the forgotten cemetery - George Bennett, Jan Ziolko
and Frederick Davis - and examines the history of the Don Jail, capital punishment in Canada and the nation's most feared hangman, Arthur Ellis.
</item 16>

<item 17>
The Sorrow and the Pity
The Sorrow and the Pity (French: Le Chagrin et la Pitié ) is a two-part 1969 documentary film by Marcel Ophüls about the collaboration between the Vichy
government and Nazi Germany during World War II.

 The film uses interviews with a German officer, collaborators, and resistance fighters from Clermont-Ferrand.

 They comment on the nature of and reasons for collaboration.

 The reasons include antisemitism, anglophobia, fear of Bolsheviks and Soviet invasion, the desire for power, and simple caution.
</item 17>

<item 18>
Unchained Memories
Unchained Memories is a 2003 documentary film about the stories of former slaves interviewed during the 1930s as part of the Federal Writers' Project and
preserved in the WPA Slave Narrative Collection.

 This HBO film interpretation directed by Ed Bell and Thomas Lennon is a compilation of slave narratives, narrated by actors, emulating the original
conversation with the interviewer.

 The slave narratives may be the most accurate in terms of the everyday activities of the enslaved, serving as personal memoirs of more than two thousand former
slaves.

 The documentary depicts the emotions of the slaves and what they endured.

 The "Master" had the opportunity to sell, trade, or kill the enslaved, for retribution should one slave not obey.
</item 18>

<item 19>
The Shame of a City
The Shame of a City is a 2006 feature-length documentary, which premiered at the Philadelphia Film Festival.

 Filmmaker Tigre Hill chronicles the 2003 Philadelphia mayoral race between Democrat incumbent mayor John Street and Republican challenger Sam Katz.

 Early polls showed Katz with a small lead in this predominantly Democratic city but twenty-seven days before the election, an FBI bug was found in the mayor’s
office.

 The discovery at first seemed like a death knell to the Street campaign and a near certain victory for Katz.

 Yet this prediction was proven wrong when Street and his supporters successfully polarized the campaign by leveling accusations of instituational racial
prejudice and playing on historical skepticism of the Republican-controlled federal government.

 As a result, Street won re-election by a sixteen-point margin.
</item 19>

<item 20>
Chicago: City on the Make
Chicago: City on the Make is an essay by Nelson Algren published in 1951.

 Initially greeted with scorn by critics and newspaper editors in the city of its gaze (The "Chicago Daily News" famously called it a "Case for Ra(n)t
Control"), it is now widely regarded by scholars as the definitive prose portrait of the city of Chicago, although it has never rivaled the literary status of
Carl Sandburg's 1916 poem "Chicago."

 Algren leans heavily on the imagery and themes developed by Sandburg, to whom Algren dedicated the book.

 Curiously, he also quietly leans upon a poem about New York called "The City" by Ben Maddow, from whom Algren lifted powerful images of urban life.

 Subsequent portraits of Chicago, such as Studs Terkel's 1985 "Chicago", have likewise leaned heavily upon Algren's work.
</item 20>
=== END ITEM id=39a1693b7da4c8fb ===
