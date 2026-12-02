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

This file has 5 items.

=== ITEM id=64a7077da2bee01e ===
Gold sentences and facts:
Sentence 0: No . Name Province Birth / death Term of active service Term of service as Chief Length in days of active service Length in days as Chief Appointed by Law school Position prior to appointment Codrington Edmund Carrington England 1769 - 1849 March 1801 -- 2 April 1806 March 1801 -- 2 April 1806 North -- Counsel to the East India Company Edmund Henry Lushington England 1766 - 1839 5 September 1801 -- 1809 15 April 1807 - 1809 North University of Cambridge Barrister Alexander Johnston Scotland 1775 - 1849 15 April 1807 -- 14 February 1809 6 November 1811 - 1819 6 November 1811 - 1819 671 + ? Maitland University of Göttingen Advocate Fiscal of Ceylon William Coke England 1776 - 1818 6 March 1809 -- 1 September 1818 † 6 March 1809 -- 1811 3,466 Maitland University of Oxford Advocate Fiscal of Ceylon 5 Henry Byrne 5 November 1818 -- 1819 -- -- Brownrigg Barrister 6 Ambrose Hardinge Giffard Ireland 1771 -- 1827 8 April 1819 -- 2 March 1827 8 April 1819 -- 2 March 1827 2,885 2,885 Brownrigg Trinity College , Dublin Advocate Fiscal of Ceylon 7 Richard Ottley 1782 -- 1845 8 May 1820 -- 1833 1 November 1827 -- 1833 Barnes Chief Justice of Grenada 8 Henry Matthews England 1789 -- 1828 10 October 1827 -- 1828 -- -- Barnes King 's College , Cambridge Advocate Fiscal of Ceylon 9 Charles Marshall England 1788 - 1873 14 June 1828 -- 3 March 1836 18 February 1833 -- 3 March 1836 2,850 1,109 Barnes Jesus College , Cambridge 10 William Rough England 1772 - 1838 18 February 1833 - 1838 -- -- Trinity College , Cambridge 11 William Norris 1834 -- 1837 27 April 1836 -- 1837 Wilmot - Horton Advocate Fiscal of Ceylon 12 John Jeremie Guernsey 1795 - 1841 10 March 1836 -- 1840 -- -- Wilmot - Horton Public prosecutor of Mauritius 13 John Fredrick Stoddart Malta 1805 - 1839 2 June 1838 -- 19 August 1839 † -- 443 -- University of Glasgow 14 Anthony Oliphant Scotland 1793 -- 1859 22 October 1838 - 1854 22 October 1838 - 1854 Attorney General of the Cape Colony 15 J.G. Hildebrand 23 November 1839 -- -- -- 16 William Ogle Carr England 1802 - 1856 19 December 1939 - 1856 17 April 1854 -- 1856 Stewart - Mackenzie King 's Advocate of Ceylon 17 John Stark 10 October 1840 -- -- -- Queen 's Advocate of Ceylon 18 Christopher Temple 28 January 1854 -- -- -- Judge of the District Court of Colombo 19 Paul Ivy Sterling 20 November 1855 -- -- -- Attorney General of Hong Kong 20 William Carpenter Rowe - 1860 1857 -- 1859 -- 21 Edward Shepherd Creasy England 1812 - 1878 -- 27 March 1860 - 1875 University of Cambridge 22 Richard Morgan -- -- -- Queen 's Advocate of Ceylon 23 George Lawson -- -- -- 24 Henry Byerley Thompson - 1867 1 January 1863 -- -- -- Queen 's Advocate of Ceylon 25 Charles Henry Stewart 11 January 1867 -- -- -- 26 Richard Cayley England 26 July 1874 -- 1882 1 October 1879 -- 1882 -- Queen 's Advocate of Ceylon 27 Lovell Burchett Clarence 5 July 1879 -- -- -- 28 Harry Dias Bandaranaike 5 July 1879 -- -- -- 29 William Hackett 3 February 1877 - 1877 3 February 1877 - 1877 -- 30 John Budd Phear England 18 October 1877 -- -- -- 31 Archibald Campbell Lawrie 1837 - 1914 6 July 1892 -- 1901 -- -- Judge of the District Court of Kandy 32 Jacobus de Wet South Africa 31 May 1882 -- 29 May 1883 31 May 1882 -- 29 May 1883 363 363 33 Bruce Burnside Bahamas 21 May 1883 -- 1893 21 May 1883 -- 1893 -- Queen 's Advocate of Ceylon 34 John Winfield Bonser 13 November 1893 -- 1902 13 November 1893 -- 1902 Chief Justice of the Straits Settlements 35 George Henry Withers -- -- -- 36 Dodwell Browne -- -- -- 37 Fredrick Charles Moncrieff 4 April 1900 -- -- -- 38 Henry Lorentz Wendt 15 October 1901 -- 28 November 1910 -- -- 39 John Page Middleton 28 January 1902 -- 1912 -- -- Puisine Judge of the Supreme Court of Cyprus 40 Charles Layard Western 26 April 1902 -- 18 June 1906 26 April 1902 -- 18 June 1906 1,514 1,514 41 Joseph Richard Grenier 28 November 1910 -- 1912 -- -- 42 Alexander Wood Renton 3 September 1905 -- 1918 22 August 1914 - 1918 -- 43 Alfred George Lascelles England 1 May 1911 -- 1914 1 May 1911 -- 1914 -- 44 Joseph Turner Hutchinson England 23 October 1906 -- 1 May 1911 23 October 1906 -- 1 May 1911 1,651 1,651 45 James Cecil Walter Pereira 4 July 1912 -- -- -- 46 James Arthur Van Langenburg -- -- -- 47 Thomas De Sampayo 1915 -- -- -- University of Cambridge Commissioner of Assize 48 George Francis Macdaniel Ennis 5 August 1912 -- -- -- 49 Walter Shaw 10 December 1914 -- -- -- Chief Justice of British Honduras 50 Gualterus Stewart Schneider -- -- -- 51 Anton Bertram 1869 - 1937 26 July 1918 -- 1925 26 July 1918 -- 1925 University of Cambridge Attorney General of Ceylon 52 Hermann Albert Loos -- -- -- 53 William Thomas Porter 12 January 1922 -- -- -- 54 Thomas Garvin 1881 - 1940 21 June 1921 -- 1935 -- -- Manning Colombo Law College Solicitor General of Ceylon 55 John Adrian St. Valentine Jayewardene 1877 -- 1927 1923 -- -- -- Manning Judge of the District Court of Colombo 56 Llwellyn Chisholm Dalton 14 March 1925 -- -- -- 57 Lewis Matthew Maartensz 18 February 1935 -- -- -- 58 Maas Thajoon Akbar 1880 - 1944 -- -- -- University of Cambridge Solicitor General of Ceylon 59 Charles Ernest St. John Branch 1865 - 1939 3 July 1925 -- 25 May 1926 3 July 1925 -- 25 May 1926 326 326 Durham University 60 Stanley Fisher 1867 - 11 December 1926 -- 1930 11 December 1926 -- 1930 Chief Justice of Trinidad and Tobago 61 Robert William Lyall Grant 17 February 1926 -- -- -- 62 Allen Drieberg 19 September 1927 -- -- -- 63 Eugene Wilfred Jayewardene Western 1874 - 1932 May 1928 -- -- -- Fletcher Member of the Colombo Municipal Council 64 Philip James Macdonell 1873 - 1940 3 October 1930 - 1936 3 October 1930 - 1936 Chief Justice of Trinidad and Tobago 65 Lucian Macull Dominic de Silva -- -- -- 66 William Edward Barber -- -- -- 67 Francis Harold Bertram 19 February 1935 -- -- -- 68 Kenneth Poyser -- -- -- 69 Francis Soertsz - 1951 12 November 1936 -- -- -- 70 Sidney Abrahams England 1885 - 1957 3 July 1936 -- 1939 3 July 1936 -- 1939 University of Cambridge 71 Francis Moseley 2 August 1936 -- -- -- 72 Vincent Fernando 11 November 1937 -- -- -- 73 Hector Hearne 21 May 1937 -- -- -- 74 Arthur Eric Keuneman 4 March 1938 -- -- -- University of Cambridge 75 Oswald Leslie De Kretser II Western 1882 - 1959 8 April 1938 -- 1945 -- -- Caldecott University College , Colombo Commissioner of Assize 76 Arthur Wijewardena 1887 - 1964 22 August 1938 -- 1950 15 January 1949 -- 1950 University of Cambridge Solicitor General of Ceylon 77 J.H.B. Nihill 18 November 1938 -- -- -- 78 John Curtois Howard 1 December 1939 -- 1945 1 December 1939 -- 1945 Attorney General of Cyprus 79 G.H.F. Cannon -- -- -- 80 Edward Jayetileke 14 May 1942 -- 11 October 1951 1950 -- 11 October 1951 3,437 Caldecott Solicitor General of Ceylon 81 Alan Rose 11 January 1945 -- 1956 11 October 1951 -- 1956 82 A.R.H. Canakeratne 1886 - 1960 28 March 1945 -- -- -- Ceylon Law College University of London Commissioner of Assize 83 Manikku Wadumestri Hendrick de Silva -- -- -- Attorney General of Ceylon 84 Felix Reginald Dias Bandaranaike I 1861 - 1947 3 September 1946 -- -- -- University of Cambridge Judge of the District Court of Colombo 85 Chellappah Nagalingam 1893 - 1958 22 July 1947 -- 1958 -- -- Ceylon Law College Attorney General of Ceylon 86 Ralph Windham 23 July 1947 -- -- -- 87 Hema Henry Basnayake 1902 - 23 October 1947 -- 3 August 1964 1 January 1956 -- 3 August 1964 6,129 3,137 Senanayake Attorney General of Ceylon 88 Edward Frederick Noel Gratiaen 22 March 1948 -- -- -- Senanayake Attorney General of Ceylon 89 E.H.T. Gunasekera 1 March 1949 -- 25 January 1962 -- 4,713 -- Senanayake 90 M.F.S. Pulle 28 September 1949 -- -- -- Senanayake 91 V.L. St. C. Swan 1 May 1950 -- -- -- Senanayake 92 H.A. de Silva 30 November 1950 -- -- -- Senanayake 93 Kairshasp Choksy Western -- -- -- 94 Henry Weerasooriya 10 July 1953 -- 24 February 1964 -- 3,881 -- Senanayake 95 K.D. de Silva 10 July 1953 -- -- -- Senanayake 96 Miliani Sansoni 10 May 1954 -- 17 November 1966 3 August 1964 -- 17 November 1966 4,574 836 Kotelawala 97 Hugh Fernando 1910 - 1976 16 May 1955 -- 17 November 1973 20 November 1966 - 17 November 1973 6,760 2,554 Kotelawala 98 Thusew Samuel Fernando 2 May 1956 -- -- -- Bandaranaike Colombo Law College Solicitor General of Sri Lanka 99 Nadaraja Sinnetamby 3 May 1956 -- -- -- Bandaranaike 100 Lionel de Silva 5 November 1959 -- -- -- Dahanayake 101 Leonard de Silva 16 August 1966 -- -- -- Senanayake 102 Henry Thambiah Northern 1906 -- 1997 1 December 1961 -- 27 May 1968 -- 2,369 -- Bandaranaike University College , Colombo Ceylon Law College University of London Commissioner of Assize 103 Kingsley Herath 25 January 1962 -- -- -- Bandaranaike 104 Asoka Abeyesundere Southern 1906 - 1988 20 April 1962 -- 3 May 1968 -- 2,205 -- Bandaranaike Ceylon Law College 105 Ponnuduraiswamy Sriskandarajah 1905 - 1968 22 June 1962 -- 8 February 1967 -- 1,692 -- Bandaranaike Ceylon University College Ceylon Law College Commissioner of Assize 106 Gardiye Punchihewage Amaraseela Silva 22 June 1962 -- 1974 1973 -- 1974 -- Bandaranaike 107 Lionel Sirimanne -- -- -- Bandaranaike 108 Vaithalingam Manicavasagar Western 1906 - 1993 17 December 1964 -- 14 December 1967 -- 1,092 -- Bandaranaike Colombo Law College Commissioner of Assize 109 Anthony Alles Central 1911 -- 2003 1964 -- 1974 -- -- Bandaranaike University of Ceylon Ceylon Law College University of London Solicitor General of Sri Lanka 110 Veeravagu Sivasubramaniam 1908 - 1985 1966 -- 1970 -- -- Senanayake University of London Commissioner of Assize 111 George Samerawickrame 18 November 1966 -- 9 April 1981 -- 5,256 -- Senanayake 112 Victor Tennekoon Central 1914 - 8 February 1967 -- 1 July 1970 1 January 1974 - 8 September 1977 1 January 1974 - 8 September 1977 1,239 + 1,346 1,346 Senanayake University of London Ceylon Law College Judge of the Court of Appeal 113 Christopher Weeramantry Western 1926 - 1967 -- 30 April 1972 -- -- Senanayake University of Ceylon University of London Commissioner of Assize 114 Oswald Leslie De Kretser III Western 1910 - 1968 -- 21 January 1972 -- -- Senanayake University College , Colombo University of London Judge of the District Court of Panadura 115 Samarapilimudalige Wijayatilake Central 1912 - 1990 1968 -- 16 May 1975 -- -- Senanayake University College , Colombo Ceylon Law College Commissioner of Assize 116 Pandita Gunawadena 1968 -- 10 February 1971 -- -- Senanayake 117 Vincent Thamotheram 1915 - 23 March 1970 -- 1980 -- -- Senanayake Ceylon University College Ceylon Law College Commissioner of Assize 118 Hector Deheragoda 22 February 1972 -- 27 December 1976 -- 1,770 -- Bandaranaike 119 Cuda Banda Walgampaya 22 February 1972 -- 3 January 1976 -- 1,411 -- Bandaranaike 120 Jaya Pathirana - 2000 22 February 1972 -- 1978 -- -- Bandaranaike 121 Dharmadasa Wimalaratne 10 April 1972 - ? 20 October 1980 -- 15 September 1985 -- 1,791 -- Bandaranaike 122 Tellipalai Rajaratnam 1920 - 1994 10 April 1972 -- 1978 -- -- Bandaranaike Commissioner of Assize 123 Donald Sirimanne 1973 -- -- -- Gopallawa 124 Cyril Udalagama 1 January 1974 -- -- -- Gopallawa 125 T.A. de S. Wijesundera 1 January 1974 -- -- -- Gopallawa 126 Malcolm Perera 1 January 1974 -- -- -- Gopallawa 127 Izadean Mohamed Ismail 1 January 1974 -- 18 December 1981 -- 2,908 -- Gopallawa 128 Joe Weereratne 1 January 1974 -- -- -- Gopallawa 129 Arulampalam Vythialingam 1 January 1974 -- -- -- Gopallawa 130 Noel Tittawela 1 January 1974 -- -- -- Gopallawa 131 Suppiah Sharvananda Northern 1923 - 2007 1 January 1974 -- 1988 29 October 1984 -- 1988 Gopallawa Colombo Law College University of London 132 Somaratne Walpita 1 January 1974 -- -- -- Gopallawa 133 Wilmot Gunasekera 2 May 1974 -- -- -- Gopallawa 134 Barnes Ratwatte II 1918 - 2004 2 December 1974 -- ? 11 April 1981 -- 22 November 1983 -- 955 -- Gopallawa Jayewardene Ceylon Law College President of the Court of Appeal of Sri Lanka 135 Raja Wanasundera Sabaragamuwa 1924 - 2012 5 June 1975 -- ? -- -- Gopallawa University College , Colombo Ceylon Law College University of London Stanford University Solicitor General of Sri Lanka 136 Percy Colin - Thomé Southern 1922 - 12 January 1976 -- 1977 29 December 1981 -- ? -- -- Gopallawa Jayewardene University of Ceylon University of Cambridge Judge of the High Court of Colombo 137 Neville Samarakoon 1919 - 1990 -- 21 October 1984 1977 -- 21 October 1984 Jayewardene University College , Colombo Colombo Law College 138 Victor Perera 24 July 1981 -- 18 August 1983 -- 755 -- Jayewardene 139 Anton Soza Western 1919 - 2013 26 January 1982 -- 3 February 1984 -- 738 -- Jayewardene University of London Judge of the Court of Appeal 140 Parinda Ranasinghe 15 November 1982 -- 1991 1988 -- 1991 Jayewardene Colombo Law College 141 Abdul Cader 8 December 1982 -- 28 May 1985 -- 902 -- Jayewardene 142 Heevi Rodrigo 8 December 1982 -- 4 December 1984 -- 727 -- Jayewardene 143 E.A.D. Atukorale 27 November 1984 -- -- -- Jayewardene 144 Herbert Thambiah Northern 1926 -- 1992 27 November 1984 -- 1992 1991 -- 1991 Jayewardene University of Ceylon Ceylon Law College Judge of the Court of Appeal 145 Lucian Hector de Alwis 27 November 1984 -- -- -- Jayewardene 146 O.S.M. Seneviratne 10 February 1986 -- -- -- Jayewardene 147 H.A.G. de Silva 10 February 1986 -- -- -- Jayewardene Mark Fernando 1941 - 2009 4 March 1988 -- 2005 -- -- Jayewardene University of Ceylon , Peradeniya A.R.B. Amerasinghe 1937 - 2013 -- -- -- A.R.N. Fernando -- -- -- Ameer Ismail 1990 -- 1994 -- -- Premadasa University of Ceylon Ceylon Law College President of the Court of Appeal of Sri Lanka Andrew Ranjan Perera -- -- -- Pathmanathan Ramanathan 1932 - 2006 -- -- -- University of Wales President of the Court of Appeal of Sri Lanka K.M.M.B. Kulatunge -- -- -- G.P.S. de Silva -- 1991 -- 1999 Sarath N. Silva 1995 -- 16 September 1999 16 September 1999 -- 7 June 2009 3,552 Kumaratunga Sri Lanka Law College University of Brussels President of the Court of Appeal of Sri Lanka Shirani Bandaranayake North Western 1958 - 30 October 1996 -- 13 January 2013 28 January 2015 -- 29 January 2015 18 May 2011 -- 13 January 2013 28 January 2015 -- 29 January 2015 5,919 + 1 606 + 1 Kumaratunga University of Colombo University of London Lawyer C.V. Vigneswaran Western 1939 - March 2001 -- October 2004 -- -- Kumaratunga University of Ceylon Ceylon Law College Judge of the Court of Appeal Asoka de Silva 1946 - 1 August 2001 -- 17 May 2011 8 June 2009 -- 17 May 2011 3,576 708 Kumaratunga University of Peradeniya University of Colombo University of Illinois at Urbana -- Champaign President of the Court of Appeal of Sri Lanka Nihal Jayasinghe 19 February 2003 -- 29 February 2008 -- 1,836 -- Kumaratunga University of Colombo Judge of the Court of Appeal Nimal Dissanayake -- 23 April 2008 -- -- Kumaratunga Shiranee Tilakawardane 19 February 2003 - 5 April 2014 -- 1,901 -- Kumaratunga Sri Lanka Law College President of the Court of Appeal of Sri Lanka Nimal Gamini Amaratunga January 2005 -- March 2014 -- -- Kumaratunga University of Colombo International Maritime Law Institute Judge of the Court of Appeal Saleem Marsoof February 2005 -- 2014 -- -- Kumaratunga University of Colombo , University of San Diego School of Law President of the Court of Appeal of Sri Lanka Andrew Somawansa North Western 28 May 2006 -- October 2008 -- -- Rajapaksa University of Ceylon University of Nevada President of the Court of Appeal of Sri Lanka Jagath Balapatabendi Southern -- -- -- Rajapaksa Ceylon Law College Judge of the Court of Appeal Kanagasabapathy Sripavan † 1952 -- 27 March 2008 -- present 30 January 2015 -- 28 February 2017 7003368200000000000 ♠ 3,682 7003118200000000000 ♠ 1,182 Rajapaksa Sri Lanka Law College Judge of the Court of Appeal P.A. Ratnayake 2 May 2008 -- 15 February 2013 -- 7003175100000000000 ♠ 1,751 -- Rajapaksa University of Brussels Chandra Ekanayake November 2008 -- 2016 -- -- Rajapaksa Sri Lanka Law College President of the Court of Appeal of Sri Lanka S.I. Imam Central 9 January 2009 -- 20 February 2013 -- 1,503 -- Rajapaksa Judge of the Court of Appeal R.K.S. Suresh Chandra 17 June 2010 -- -- -- Rajapaksa Sathya Hettige 10 July 2011 -- 18 April 2014 -- 1,013 -- Rajapaksa University of Colombo President of the Court of Appeal of Sri Lanka Priyasath Dep † 10 July 2011 -- present 02 March 2017 - present -- 7003248200000000000 ♠ 2,482 -- Rajapaksa University of Colombo International Institute of Social Studies Solicitor General of Sri Lanka Eva Wansundera † North Western 7 July 2012 -- present -- 7003211900000000000 ♠ 2,119 -- Rajapaksa Sri Lanka Law College University of Leicester Attorney General of Sri Lanka Mohan Peiris ♠ 15 January 2013 -- 28 January 2015 15 January 2013 -- 28 January 2015 743 743 Rajapaksa Sri Lanka Law College Attorney General of Sri Lanka Rohini Marasinghe 26 April 2013 -- 2015 -- -- Rajapaksa University of Hartford Judge of the Court of Appeal Buwaneka Aluwihare † 4 December 2013 -- present -- 7003160400000000000 ♠ 1,604 -- Rajapaksa University of London Additional Solicitor General of Sri Lanka Sisira de Abrew † Western 7 May 2014 -- present -- 7003145000000000000 ♠ 1,450 -- Rajapaksa Sri Lanka Law College President of the Court of Appeal of Sri Lanka Sarath de Abrew 1953 -- 2016 7 May 2014 -- January 2016 -- -- Rajapaksa Sri Lanka Law College Judge of the Court of Appeal Priyantha Jayawardena † 7 May 2014 -- present -- 7003145000000000000 ♠ 1,450 -- Rajapaksa Sri Lanka Law College University of Aberdeen Upali Abeyratne † 17 December 2014 -- present -- 7003122600000000000 ♠ 1,226 -- Rajapaksa Judge of the Court of Appeal Anil Goonaratne † 30 January 2015 -- present -- 7003118200000000000 ♠ 1,182 -- Sirisena Sri Lanka Law College University of Exeter Judge of the Court of Appeal Kankanithanthri Chitrasiri † 3 December 2015 -- present -- 7002875000000000000 ♠ 875 -- Sirisena University of Sri Lanka Queen Mary University of London Judge of the Court of Appeal Nalin Perera † 3 March 2016 -- present -- 7002784000000000000 ♠ 784 -- Sirisena Judge of the Court of Appeal Prasanna Sujeewa Jayawardena † 16 June 2016 -- present -- 7002679000000000000 ♠ 679 -- Sirisena University of Colombo Judge of the Court of Appeal
  Fact 0.0: Edmund Carrington was from England, born 1769 and died 1849.
  Fact 0.1: Edmund Carrington's active service term was March 1801 to 2 April 1806.
  Fact 0.2: Edmund Carrington's province was North.
  Fact 0.3: Edmund Carrington's prior position was counsel to the East India Company.
  Fact 0.4: Edmund Henry Lushington was from England, born 1766 and died 1839.
  Fact 0.5: Edmund Henry Lushington's active service term began 5 September 1801 and ended in 1809.
  Fact 0.6: Edmund Henry Lushington's term as chief was 15 April 1807 to 1809.
  Fact 0.7: Edmund Henry Lushington's province was North.
  Fact 0.8: Edmund Henry Lushington studied at the University of Cambridge.
  Fact 0.9: Edmund Henry Lushington's prior position was barrister.
  Fact 0.10: Alexander Johnston was from Scotland, born 1775 and died 1849.
  Fact 0.11: Alexander Johnston's active service term was 15 April 1807 to 14 February 1809.
  Fact 0.12: Alexander Johnston's term as chief was 6 November 1811 to 1819.
  Fact 0.13: Alexander Johnston was appointed by Maitland.
  Fact 0.14: Alexander Johnston studied at the University of Göttingen.
  Fact 0.15: Alexander Johnston's prior position was Advocate Fiscal of Ceylon.
  Fact 0.16: William Coke was from England, born 1776 and died 1818.
  Fact 0.17: William Coke's active service term was 6 March 1809 to 1 September 1818.
  Fact 0.18: William Coke's term as chief was 6 March 1809 to 1811.
  Fact 0.19: William Coke was appointed by Maitland.
  Fact 0.20: William Coke studied at the University of Oxford.
  Fact 0.21: William Coke's prior position was Advocate Fiscal of Ceylon.
  Fact 0.22: Henry Byrne was chief from 5 November 1818 to 1819.
  Fact 0.23: Henry Byrne was appointed by Brownrigg.
  Fact 0.24: Henry Byrne's prior position was barrister.
  Fact 0.25: Ambrose Hardinge Giffard was from Ireland, born 1771 and died 1827.
  Fact 0.26: Ambrose Hardinge Giffard's active service term was 8 April 1819 to 2 March 1827.
  Fact 0.27: Ambrose Hardinge Giffard was appointed by Brownrigg.
  Fact 0.28: Ambrose Hardinge Giffard studied at Trinity College, Dublin.
  Fact 0.29: Ambrose Hardinge Giffard's prior position was Advocate Fiscal of Ceylon.
  Fact 0.30: Richard Ottley lived from 1782 to 1845.
  Fact 0.31: Richard Ottley's active service term was 8 May 1820 to 1833.
  Fact 0.32: Richard Ottley's term as chief was 1 November 1827 to 1833.
  Fact 0.33: Richard Ottley was appointed by Barnes.
  Fact 0.34: Richard Ottley's prior position was Chief Justice of Grenada.
  Fact 0.35: Henry Matthews was from England, born 1789 and died 1828.
  Fact 0.36: Henry Matthews's active service term was 10 October 1827 to 1828.
  Fact 0.37: Henry Matthews was appointed by Barnes.
  Fact 0.38: Henry Matthews studied at King's College, Cambridge.
  Fact 0.39: Henry Matthews's prior position was Advocate Fiscal of Ceylon.
  Fact 0.40: Charles Marshall was from England, born 1788 and died 1873.
  Fact 0.41: Charles Marshall's active service term was 14 June 1828 to 3 March 1836.
  Fact 0.42: Charles Marshall's term as chief was 18 February 1833 to 3 March 1836.
  Fact 0.43: Charles Marshall was appointed by Barnes.
  Fact 0.44: Charles Marshall studied at Jesus College, Cambridge.
  Fact 0.45: William Rough was from England, born 1772 and died 1838.
  Fact 0.46: William Rough's term was 18 February 1833 to 1838.
  Fact 0.47: William Rough studied at Trinity College, Cambridge.
  Fact 0.48: William Norris's term was 27 April 1836 to 1837.
  Fact 0.49: William Norris was appointed by Wilmot-Horton.
  Fact 0.50: William Norris's prior position was Advocate Fiscal of Ceylon.
  Fact 0.51: John Jeremie was from Guernsey, born 1795 and died 1841.
  Fact 0.52: John Jeremie's term was 10 March 1836 to 1840.
  Fact 0.53: John Jeremie was appointed by Wilmot-Horton.
  Fact 0.54: John Jeremie's prior position was public prosecutor of Mauritius.
  Fact 0.55: John Fredrick Stoddart was from Malta, born 1805 and died 1839.
  Fact 0.56: John Fredrick Stoddart's active service term was 2 June 1838 to 19 August 1839.
  Fact 0.57: John Fredrick Stoddart's length of active service was 443 days.
  Fact 0.58: John Fredrick Stoddart studied at the University of Glasgow.
  Fact 0.59: Anthony Oliphant was from Scotland, born 1793 and died 1859.
  Fact 0.60: Anthony Oliphant's active service term was 22 October 1838 to 1854.
  Fact 0.61: Anthony Oliphant's term as chief was 22 October 1838 to 1854.
  Fact 0.62: Anthony Oliphant's prior position was Attorney General of the Cape Colony.
  Fact 0.63: J.G. Hildebrand's term began 23 November 1839.
  Fact 0.64: William Ogle Carr was from England, born 1802 and died 1856.
  Fact 0.65: William Ogle Carr's term was 17 April 1854 to 1856.
  Fact 0.66: William Ogle Carr was appointed by Stewart-Mackenzie.
  Fact 0.67: William Ogle Carr's prior position was King's Advocate of Ceylon.
  Fact 0.68: John Stark's term began 10 October 1840.
  Fact 0.69: John Stark's prior position was Queen's Advocate of Ceylon.
  Fact 0.70: Christopher Temple's term began 28 January 1854.
  Fact 0.71: Christopher Temple's prior position was judge of the District Court of Colombo.
  Fact 0.72: Paul Ivy Sterling's term began 20 November 1855.
  Fact 0.73: Paul Ivy Sterling's prior position was Attorney General of Hong Kong.
  Fact 0.74: William Carpenter Rowe died in 1860.
  Fact 0.75: William Carpenter Rowe's term was 1857 to 1859.
  Fact 0.76: Edward Shepherd Creasy was from England, born 1812 and died 1878.
  Fact 0.77: Edward Shepherd Creasy's term was 27 March 1860 to 1875.
  Fact 0.78: Edward Shepherd Creasy studied at the University of Cambridge.
  Fact 0.79: Richard Morgan's prior position was Queen's Advocate of Ceylon.
  Fact 0.80: George Lawson has no recorded dates in the table.
  Fact 0.81: Henry Byerley Thompson died in 1867.
  Fact 0.82: Henry Byerley Thompson's term began 1 January 1863.
  Fact 0.83: Henry Byerley Thompson's prior position was Queen's Advocate of Ceylon.
  Fact 0.84: Charles Henry Stewart's term began 11 January 1867.
  Fact 0.85: Richard Cayley was from England.
  Fact 0.86: Richard Cayley's term was 26 July 1874 to 1882.
  Fact 0.87: Richard Cayley's term as chief was 1 October 1879 to 1882.
  Fact 0.88: Richard Cayley's prior position was Queen's Advocate of Ceylon.
  Fact 0.89: Lovell Burchett Clarence's term began 5 July 1879.
  Fact 0.90: Harry Dias Bandaranaike's term began 5 July 1879.
  Fact 0.91: William Hackett's term was 3 February 1877 to 1877.
  Fact 0.92: John Budd Phear was from England and his term began 18 October 1877.
  Fact 0.93: Archibald Campbell Lawrie lived from 1837 to 1914.
  Fact 0.94: Archibald Campbell Lawrie's term was 6 July 1892 to 1901.
  Fact 0.95: Archibald Campbell Lawrie's prior position was judge of the District Court of Kandy.
  Fact 0.96: Jacobus de Wet was from South Africa.
  Fact 0.97: Jacobus de Wet's term was 31 May 1882 to 29 May 1883, a length of 363 days.
  Fact 0.98: Bruce Burnside was from the Bahamas.
  Fact 0.99: Bruce Burnside's term was 21 May 1883 to 1893.
  Fact 0.100: Bruce Burnside's prior position was Queen's Advocate of Ceylon.
  Fact 0.101: John Winfield Bonser's term was 13 November 1893 to 1902.
  Fact 0.102: John Winfield Bonser's prior position was Chief Justice of the Straits Settlements.
  Fact 0.103: George Henry Withers has no recorded dates in the table.
  Fact 0.104: Dodwell Browne has no recorded dates in the table.
  Fact 0.105: Fredrick Charles Moncrieff's term began 4 April 1900.
  Fact 0.106: Henry Lorentz Wendt's term was 15 October 1901 to 28 November 1910.
  Fact 0.107: John Page Middleton's term was 28 January 1902 to 1912.
  Fact 0.108: John Page Middleton's prior position was judge of the Supreme Court of Cyprus.
  Fact 0.109: Charles Layard Western's term was 26 April 1902 to 18 June 1906, a length of 1,514 days.
  Fact 0.110: Joseph Richard Grenier's term was 28 November 1910 to 1912.
  Fact 0.111: Alexander Wood Renton's term was 3 September 1905 to 1918.
  Fact 0.112: Alexander Wood Renton's term as chief was 22 August 1914 to 1918.
  Fact 0.113: Alfred George Lascelles was from England and his term was 1 May 1911 to 1914.
  Fact 0.114: Joseph Turner Hutchinson was from England and his term was 23 October 1906 to 1 May 1911, a length of 1,651 days.
  Fact 0.115: James Cecil Walter Pereira's term began 4 July 1912.
  Fact 0.116: James Arthur Van Langenburg has no recorded dates in the table.
  Fact 0.117: Thomas De Sampayo's term began in 1915.
  Fact 0.118: Thomas De Sampayo studied at the University of Cambridge.
  Fact 0.119: Thomas De Sampayo's prior position was Commissioner of Assize.
  Fact 0.120: George Francis Macdaniel Ennis's term began 5 August 1912.
  Fact 0.121: Walter Shaw's term began 10 December 1914.
  Fact 0.122: Walter Shaw's prior position was Chief Justice of British Honduras.
  Fact 0.123: Gualterus Stewart Schneider has no recorded dates in the table.
  Fact 0.124: Anton Bertram lived from 1869 to 1937.
  Fact 0.125: Anton Bertram's term was 26 July 1918 to 1925.
  Fact 0.126: Anton Bertram studied at the University of Cambridge.
  Fact 0.127: Anton Bertram's prior position was Attorney General of Ceylon.
  Fact 0.128: Hermann Albert Loos has no recorded dates in the table.
  Fact 0.129: William Thomas Porter's term began 12 January 1922.
  Fact 0.130: Thomas Garvin lived from 1881 to 1940.
  Fact 0.131: Thomas Garvin's term was 21 June 1921 to 1935.
  Fact 0.132: Thomas Garvin studied at Colombo Law College.
  Fact 0.133: Thomas Garvin's prior position was Solicitor General of Ceylon.
  Fact 0.134: John Adrian St. Valentine Jayewardene lived from 1877 to 1927.
  Fact 0.135: John Adrian St. Valentine Jayewardene's term began in 1923.
  Fact 0.136: John Adrian St. Valentine Jayewardene was appointed by Manning.
  Fact 0.137: John Adrian St. Valentine Jayewardene's prior position was judge of the District Court of Colombo.
  Fact 0.138: Llwellyn Chisholm Dalton's term began 14 March 1925.
  Fact 0.139: Lewis Matthew Maartensz's term began 18 February 1935.
  Fact 0.140: Maas Thajoon Akbar lived from 1880 to 1944.
  Fact 0.141: Maas Thajoon Akbar studied at the University of Cambridge.
  Fact 0.142: Maas Thajoon Akbar's prior position was Solicitor General of Ceylon.
  Fact 0.143: Charles Ernest St. John Branch lived from 1865 to 1939.
  Fact 0.144: Charles Ernest St. John Branch's term was 3 July 1925 to 25 May 1926, a length of 326 days.
  Fact 0.145: Charles Ernest St. John Branch studied at Durham University.
  Fact 0.146: Stanley Fisher was born in 1867.
  Fact 0.147: Stanley Fisher's term was 11 December 1926 to 1930.
  Fact 0.148: Stanley Fisher's prior position was Chief Justice of Trinidad and Tobago.
  Fact 0.149: Robert William Lyall Grant's term began 17 February 1926.
  Fact 0.150: Allen Drieberg's term began 19 September 1927.
  Fact 0.151: Eugene Wilfred Jayewardene lived from 1874 to 1932.
  Fact 0.152: Eugene Wilfred Jayewardene's term began in May 1928.
  Fact 0.153: Eugene Wilfred Jayewardene's prior position was member of the Colombo Municipal Council.
  Fact 0.154: Philip James Macdonell lived from 1873 to 1940.
  Fact 0.155: Philip James Macdonell's term was 3 October 1930 to 1936.
  Fact 0.156: Philip James Macdonell's prior position was Chief Justice of Trinidad and Tobago.
  Fact 0.157: Lucian Macull Dominic de Silva has no recorded dates in the table.
  Fact 0.158: William Edward Barber has no recorded dates in the table.
  Fact 0.159: Francis Harold Bertram's term began 19 February 1935.
  Fact 0.160: Kenneth Poyser has no recorded dates in the table.
  Fact 0.161: Francis Soertsz's term began 12 November 1936.
  Fact 0.162: Sidney Abrahams was from England, born 1885 and died 1957.
  Fact 0.163: Sidney Abrahams's term was 3 July 1936 to 1939.
  Fact 0.164: Sidney Abrahams studied at the University of Cambridge.
  Fact 0.165: Francis Moseley's term began 2 August 1936.
  Fact 0.166: Vincent Fernando's term began 11 November 1937.
  Fact 0.167: Hector Hearne's term began 21 May 1937.
  Fact 0.168: Arthur Eric Keuneman's term began 4 March 1938.
  Fact 0.169: Arthur Eric Keuneman studied at the University of Cambridge.
  Fact 0.170: Oswald Leslie De Kretser II lived from 1882 to 1959.
  Fact 0.171: Oswald Leslie De Kretser II's term was 8 April 1938 to 1945.
  Fact 0.172: Oswald Leslie De Kretser II studied at Caldecott and University College, Colombo.
  Fact 0.173: Oswald Leslie De Kretser II's prior position was Commissioner of Assize.
  Fact 0.174: Arthur Wijewardena lived from 1887 to 1964.
  Fact 0.175: Arthur Wijewardena's term was 22 August 1938 to 1950.
  Fact 0.176: Arthur Wijewardena's term as chief was 15 January 1949 to 1950.
  Fact 0.177: Arthur Wijewardena studied at the University of Cambridge.
  Fact 0.178: Arthur Wijewardena's prior position was Solicitor General of Ceylon.
  Fact 0.179: J.H.B. Nihill's term began 18 November 1938.
  Fact 0.180: John Curtois Howard's term was 1 December 1939 to 1945.
  Fact 0.181: John Curtois Howard's prior position was Attorney General of Cyprus.
  Fact 0.182: G.H.F. Cannon has no recorded dates in the table.
  Fact 0.183: Edward Jayetileke's term was 14 May 1942 to 11 October 1951, a length of 3,437 days.
  Fact 0.184: Edward Jayetileke studied at Caldecott.
  Fact 0.185: Edward Jayetileke's prior position was Solicitor General of Ceylon.
  Fact 0.186: Alan Rose's term was 11 January 1945 to 1956.
  Fact 0.187: A.R.H. Canakeratne lived from 1886 to 1960.
  Fact 0.188: A.R.H. Canakeratne's term began 28 March 1945.
  Fact 0.189: A.R.H. Canakeratne studied at Ceylon Law College and the University of London.
  Fact 0.190: A.R.H. Canakeratne's prior position was Commissioner of Assize.
  Fact 0.191: Manikku Wadumestri Hendrick de Silva has no recorded dates in the table.
  Fact 0.192: Manikku Wadumestri Hendrick de Silva's prior position was Attorney General of Ceylon.
  Fact 0.193: Felix Reginald Dias Bandaranaike I lived from 1861 to 1947.
  Fact 0.194: Felix Reginald Dias Bandaranaike I's term began 3 September 1946.
  Fact 0.195: Felix Reginald Dias Bandaranaike I studied at the University of Cambridge.
  Fact 0.196: Felix Reginald Dias Bandaranaike I's prior position was judge of the District Court of Colombo.
  Fact 0.197: Chellappah Nagalingam lived from 1893 to 1958.
  Fact 0.198: Chellappah Nagalingam's term was 22 July 1947 to 1958.
  Fact 0.199: Chellappah Nagalingam studied at Ceylon Law College.
  Fact 0.200: Chellappah Nagalingam's prior position was Attorney General of Ceylon.
  Fact 0.201: Ralph Windham's term began 23 July 1947.
  Fact 0.202: Hema Henry Basnayake was born in 1902 and his term began 23 October 1947.
  Fact 0.203: Hema Henry Basnayake's term ended 3 August 1964, a length of 6,129 days.
  Fact 0.204: Hema Henry Basnayake's term as chief was 1 January 1956 to 3 August 1964, a length of 3,137 days.
  Fact 0.205: Hema Henry Basnayake's prior position was Attorney General of Ceylon.
  Fact 0.206: Edward Frederick Noel Gratiaen's term began 22 March 1948.
  Fact 0.207: E.H.T. Gunasekera's term was 1 March 1949 to 25 January 1962, a length of 4,713 days.
  Fact 0.208: M.F.S. Pulle's term began 28 September 1949.
  Fact 0.209: V.L. St. C. Swan's term began 1 May 1950.
  Fact 0.210: H.A. de Silva's term began 30 November 1950.
  Fact 0.211: Kairshasp Choksy has no recorded dates in the table.
  Fact 0.212: Henry Weerasooriya's term was 10 July 1953 to 24 February 1964, a length of 3,881 days.
  Fact 0.213: K.D. de Silva's term began 10 July 1953.
  Fact 0.214: Miliani Sansoni's term was 10 May 1954 to 17 November 1966, a length of 4,574 days.
  Fact 0.215: Miliani Sansoni's term as chief was 3 August 1964 to 17 November 1966, a length of 836 days.
  Fact 0.216: Hugh Fernando lived from 1910 to 1976.
  Fact 0.217: Hugh Fernando's term was 16 May 1955 to 17 November 1973, a length of 6,760 days.
  Fact 0.218: Hugh Fernando's term as chief was 20 November 1966 to 17 November 1973, a length of 2,554 days.
  Fact 0.219: Thusew Samuel Fernando's term began 2 May 1956.
  Fact 0.220: Thusew Samuel Fernando studied at Colombo Law College.
  Fact 0.221: Thusew Samuel Fernando's prior position was Solicitor General of Sri Lanka.
  Fact 0.222: Nadaraja Sinnetamby's term began 3 May 1956.
  Fact 0.223: Lionel de Silva's term began 5 November 1959.
  Fact 0.224: Leonard de Silva's term began 16 August 1966.
  Fact 0.225: Henry Thambiah was from the Northern province, born 1906 and died 1997.
  Fact 0.226: Henry Thambiah's term was 1 December 1961 to 27 May 1968, a length of 2,369 days.
  Fact 0.227: Henry Thambiah studied at University College, Colombo, Ceylon Law College and the University of London.
  Fact 0.228: Henry Thambiah's prior position was Commissioner of Assize.
  Fact 0.229: Kingsley Herath's term began 25 January 1962.
  Fact 0.230: Asoka Abeyesundere was from the Southern province, born 1906 and died 1988.
  Fact 0.231: Asoka Abeyesundere's term was 20 April 1962 to 3 May 1968, a length of 2,205 days.
  Fact 0.232: Asoka Abeyesundere studied at Ceylon Law College.
  Fact 0.233: Ponnuduraiswamy Sriskandarajah lived from 1905 to 1968.
  Fact 0.234: Ponnuduraiswamy Sriskandarajah's term was 22 June 1962 to 8 February 1967, a length of 1,692 days.
  Fact 0.235: Ponnuduraiswamy Sriskandarajah studied at Ceylon University College and Ceylon Law College.
  Fact 0.236: Ponnuduraiswamy Sriskandarajah's prior position was Commissioner of Assize.
  Fact 0.237: Gardiye Punchihewage Amaraseela Silva's term was 22 June 1962 to 1974.
  Fact 0.238: Gardiye Punchihewage Amaraseela Silva's term as chief was 1973 to 1974.
  Fact 0.239: Lionel Sirimanne has no recorded dates in the table.
  Fact 0.240: Vaithalingam Manicavasagar was from the Western province, born 1906 and died 1993.
  Fact 0.241: Vaithalingam Manicavasagar's term was 17 December 1964 to 14 December 1967, a length of 1,092 days.
  Fact 0.242: Vaithalingam Manicavasagar studied at Colombo Law College.
  Fact 0.243: Vaithalingam Manicavasagar's prior position was Commissioner of Assize.
  Fact 0.244: Anthony Alles was from the Central province, born 1911 and died 2003.
  Fact 0.245: Anthony Alles's term was 1964 to 1974.
  Fact 0.246: Anthony Alles studied at the University of Ceylon, Ceylon Law College and the University of London.
  Fact 0.247: Anthony Alles's prior position was Solicitor General of Sri Lanka.
  Fact 0.248: Veeravagu Sivasubramaniam lived from 1908 to 1985.
  Fact 0.249: Veeravagu Sivasubramaniam's term was 1966 to 1970.
  Fact 0.250: Veeravagu Sivasubramaniam studied at the University of London.
  Fact 0.251: Veeravagu Sivasubramaniam's prior position was Commissioner of Assize.
  Fact 0.252: George Samerawickrame's term was 18 November 1966 to 9 April 1981, a length of 5,256 days.
  Fact 0.253: Victor Tennekoon was from the Central province and was born in 1914.
  Fact 0.254: Victor Tennekoon's term as chief was 1 January 1974 to 8 September 1977.
  Fact 0.255: Victor Tennekoon studied at the University of London and Ceylon Law College.
  Fact 0.256: Victor Tennekoon's prior position was Judge of the Court of Appeal.
  Fact 0.257: Christopher Weeramantry was from the Western province, born 1926 and died 1967.
  Fact 0.258: Christopher Weeramantry's term began 30 April 1972.
  Fact 0.259: Christopher Weeramantry studied at the University of Ceylon and the University of London.
  Fact 0.260: Christopher Weeramantry's prior position was Commissioner of Assize.
  Fact 0.261: Oswald Leslie De Kretser III was from the Western province, born 1910 and died 1968.
  Fact 0.262: Oswald Leslie De Kretser III's term began 21 January 1972.
  Fact 0.263: Oswald Leslie De Kretser III studied at University College, Colombo and the University of London.
  Fact 0.264: Oswald Leslie De Kretser III's prior position was judge of the District Court of Panadura.
  Fact 0.265: Samarapilimudalige Wijayatilake was from the Central province, born 1912 and died 1990.
  Fact 0.266: Samarapilimudalige Wijayatilake's term was 1968 to 16 May 1975.
  Fact 0.267: Samarapilimudalige Wijayatilake studied at University College, Colombo and Ceylon Law College.
  Fact 0.268: Samarapilimudalige Wijayatilake's prior position was Commissioner of Assize.
  Fact 0.269: Pandita Gunawadena's term was 1968 to 10 February 1971.
  Fact 0.270: Vincent Thamotheram was born in 1915 and died on 23 March 1970.
  Fact 0.271: Vincent Thamotheram studied at Ceylon University College and Ceylon Law College.
  Fact 0.272: Vincent Thamotheram's prior position was Commissioner of Assize.
  Fact 0.273: Hector Deheragoda's term was 22 February 1972 to 27 December 1976, a length of 1,770 days.
  Fact 0.274: Cuda Banda Walgampaya's term was 22 February 1972 to 3 January 1976, a length of 1,411 days.
  Fact 0.275: Jaya Pathirana died in 2000.
  Fact 0.276: Jaya Pathirana's term was 22 February 1972 to 1978.
  Fact 0.277: Dharmadasa Wimalaratne's term began 10 April 1972.
  Fact 0.278: Dharmadasa Wimalaratne's term as chief was 20 October 1980 to 15 September 1985, a length of 1,791 days.
  Fact 0.279: Tellipalai Rajaratnam lived from 1920 to 1994.
  Fact 0.280: Tellipalai Rajaratnam's term was 10 April 1972 to 1978.
  Fact 0.281: Tellipalai Rajaratnam's prior position was Commissioner of Assize.
  Fact 0.282: Donald Sirimanne's term began in 1973.
  Fact 0.283: Cyril Udalagama's term began 1 January 1974.
  Fact 0.284: T.A. de S. Wijesundera's term began 1 January 1974.
  Fact 0.285: Malcolm Perera's term began 1 January 1974.
  Fact 0.286: Izadean Mohamed Ismail's term was 1 January 1974 to 18 December 1981, a length of 2,908 days.
  Fact 0.287: Joe Weereratne's term began 1 January 1974.
  Fact 0.288: Arulampalam Vythialingam's term began 1 January 1974.
  Fact 0.289: Noel Tittawela's term began 1 January 1974.
  Fact 0.290: Suppiah Sharvananda was from the Northern province, born 1923 and died 2007.
  Fact 0.291: Suppiah Sharvananda's term was 1 January 1974 to 1988.
  Fact 0.292: Suppiah Sharvananda's term as chief was 29 October 1984 to 1988.
  Fact 0.293: Suppiah Sharvananda studied at Colombo Law College and the University of London.
  Fact 0.294: Somaratne Walpita's term began 1 January 1974.
  Fact 0.295: Wilmot Gunasekera's term began 2 May 1974.
  Fact 0.296: Barnes Ratwatte II lived from 1918 to 2004.
  Fact 0.297: Barnes Ratwatte II's term began 2 December 1974.
  Fact 0.298: Barnes Ratwatte II's term as chief was 11 April 1981 to 22 November 1983, a length of 955 days.
  Fact 0.299: Barnes Ratwatte II studied at Ceylon Law College.
  Fact 0.300: Barnes Ratwatte II's prior position was President of the Court of Appeal of Sri Lanka.
  Fact 0.301: Raja Wanasundera was from the Sabaragamuwa province, born 1924 and died 2012.
  Fact 0.302: Raja Wanasundera's term began 5 June 1975.
  Fact 0.303: Raja Wanasundera studied at University College, Colombo, Ceylon Law College, the University of London and Stanford University.
  Fact 0.304: Raja Wanasundera's prior position was Solicitor General of Sri Lanka.
  Fact 0.305: Percy Colin-Thomé was from the Southern province, born 1922.
  Fact 0.306: Percy Colin-Thomé's term began 12 January 1976 and ran to 1977.
  Fact 0.307: Percy Colin-Thomé's term as chief began 29 December 1981.
  Fact 0.308: Percy Colin-Thomé studied at the University of Ceylon and the University of Cambridge.
  Fact 0.309: Percy Colin-Thomé's prior position was judge of the High Court of Colombo.
  Fact 0.310: Neville Samarakoon lived from 1919 to 1990.
  Fact 0.311: Neville Samarakoon's term as chief was 1977 to 21 October 1984.
  Fact 0.312: Neville Samarakoon studied at University College, Colombo and Colombo Law College.
  Fact 0.313: Victor Perera's term was 24 July 1981 to 18 August 1983, a length of 755 days.
  Fact 0.314: Anton Soza was from the Western province, born 1919 and died 2013.
  Fact 0.315: Anton Soza's term was 26 January 1982 to 3 February 1984, a length of 738 days.
  Fact 0.316: Anton Soza studied at the University of London.
  Fact 0.317: Anton Soza's prior position was Judge of the Court of Appeal.
  Fact 0.318: Parinda Ranasinghe's term was 15 November 1982 to 1991.
  Fact 0.319: Parinda Ranasinghe's term as chief was 1988 to 1991.
  Fact 0.320: Parinda Ranasinghe studied at Colombo Law College.
  Fact 0.321: Abdul Cader's term was 8 December 1982 to 28 May 1985, a length of 902 days.
  Fact 0.322: Heevi Rodrigo's term was 8 December 1982 to 4 December 1984, a length of 727 days.
  Fact 0.323: E.A.D. Atukorale's term began 27 November 1984.
  Fact 0.324: Herbert Thambiah was from the Northern province, born 1926 and died 1992.
  Fact 0.325: Herbert Thambiah's term began 27 November 1984 and ended in 1992.
  Fact 0.326: Herbert Thambiah's term as chief was in 1991.
  Fact 0.327: Herbert Thambiah studied at the University of Ceylon and Ceylon Law College.
  Fact 0.328: Herbert Thambiah's prior position was Judge of the Court of Appeal.
  Fact 0.329: Lucian Hector de Alwis's term began 27 November 1984.
  Fact 0.330: O.S.M. Seneviratne's term began 10 February 1986.
  Fact 0.331: H.A.G. de Silva's term began 10 February 1986.
  Fact 0.332: Mark Fernando lived from 1941 to 2009.
  Fact 0.333: Mark Fernando's term began 4 March 1988 and ended in 2005.
  Fact 0.334: Mark Fernando studied at the University of Ceylon, Peradeniya.
  Fact 0.335: A.R.B. Amerasinghe lived from 1937 to 2013.
  Fact 0.336: A.R.N. Fernando has no recorded dates in the table.
  Fact 0.337: Ameer Ismail's term was 1990 to 1994.
  Fact 0.338: Ameer Ismail studied at the University of Ceylon and Ceylon Law College.
  Fact 0.339: Ameer Ismail's prior position was President of the Court of Appeal of Sri Lanka.
  Fact 0.340: Andrew Ranjan Perera has no recorded dates in the table.
  Fact 0.341: Pathmanathan Ramanathan lived from 1932 to 2006.
  Fact 0.342: Pathmanathan Ramanathan studied at the University of Wales.
  Fact 0.343: Pathmanathan Ramanathan's prior position was President of the Court of Appeal of Sri Lanka.
  Fact 0.344: K.M.M.B. Kulatunge has no recorded dates in the table.
  Fact 0.345: G.P.S. de Silva's term was 1991 to 1999.
  Fact 0.346: Sarath N. Silva's term began 16 September 1999 and ended 7 June 2009, a length of 3,552 days.
  Fact 0.347: Sarath N. Silva was appointed by Kumaratunga.
  Fact 0.348: Sarath N. Silva studied at Sri Lanka Law College and the University of Brussels.
  Fact 0.349: Sarath N. Silva's prior position was President of the Court of Appeal of Sri Lanka.
  Fact 0.350: Shirani Bandaranayake was from the North Western province and was born in 1958.
  Fact 0.351: Shirani Bandaranayake was appointed by Kumaratunga.
  Fact 0.352: Shirani Bandaranayake studied at the University of Colombo and the University of London.
  Fact 0.353: Shirani Bandaranayake's prior position was lawyer.
  Fact 0.354: C.V. Vigneswaran was from the Western province, born 1939 and died in March 2001.
  Fact 0.355: C.V. Vigneswaran's term began in October 2004.
  Fact 0.356: C.V. Vigneswaran was appointed by Kumaratunga.
  Fact 0.357: C.V. Vigneswaran studied at the University of Ceylon and Ceylon Law College.
  Fact 0.358: C.V. Vigneswaran's prior position was Judge of the Court of Appeal.
  Fact 0.359: Asoka de Silva lived from 1946 to 1 August 2001.
  Fact 0.360: Asoka de Silva's term began 17 May 2011.
  Fact 0.361: Asoka de Silva's active service length was 3,576 days.
  Fact 0.362: Asoka de Silva's term as chief was 8 June 2009 to 17 May 2011, a length of 708 days.
  Fact 0.363: Asoka de Silva was appointed by Kumaratunga.
  Fact 0.364: Asoka de Silva studied at the University of Peradeniya, the University of Colombo and the University of Illinois at Urbana-Champaign.
  Fact 0.365: Asoka de Silva's prior position was President of the Court of Appeal of Sri Lanka.
  Fact 0.366: Nihal Jayasinghe's term was 19 February 2003 to 29 February 2008, a length of 1,836 days.
  Fact 0.367: Nihal Jayasinghe was appointed by Kumaratunga.
  Fact 0.368: Nihal Jayasinghe studied at the University of Colombo.
  Fact 0.369: Nihal Jayasinghe's prior position was Judge of the Court of Appeal.
  Fact 0.370: Nimal Dissanayake's term began 23 April 2008.
  Fact 0.371: Nimal Dissanayake was appointed by Kumaratunga.
  Fact 0.372: Shiranee Tilakawardane's term was 19 February 2003 to 5 April 2014, a length of 1,901 days.
  Fact 0.373: Shiranee Tilakawardane was appointed by Kumaratunga.
  Fact 0.374: Shiranee Tilakawardane studied at Sri Lanka Law College.
  Fact 0.375: Shiranee Tilakawardane's prior position was President of the Court of Appeal of Sri Lanka.
  Fact 0.376: Nimal Gamini Amaratunga's term began in January 2005 and ended in March 2014.
  Fact 0.377: Nimal Gamini Amaratunga was appointed by Kumaratunga.
  Fact 0.378: Nimal Gamini Amaratunga studied at the University of Colombo and the International Maritime Law Institute.
  Fact 0.379: Nimal Gamini Amaratunga's prior position was Judge of the Court of Appeal.
  Fact 0.380: Saleem Marsoof's term began in February 2005 and ended in 2014.
  Fact 0.381: Saleem Marsoof was appointed by Kumaratunga.
  Fact 0.382: Saleem Marsoof studied at the University of Colombo and the University of San Diego School of Law.
  Fact 0.383: Saleem Marsoof's prior position was President of the Court of Appeal of Sri Lanka.
  Fact 0.384: Andrew Somawansa was from the North Western province.
  Fact 0.385: Andrew Somawansa's term began 28 May 2006 and ended in October 2008.
  Fact 0.386: Andrew Somawansa was appointed by Rajapaksa.
  Fact 0.387: Andrew Somawansa studied at the University of Ceylon and the University of Nevada.
  Fact 0.388: Andrew Somawansa's prior position was President of the Court of Appeal of Sri Lanka.
  Fact 0.389: Jagath Balapatabendi was from the Southern province.
  Fact 0.390: Jagath Balapatabendi was appointed by Rajapaksa.
  Fact 0.391: Jagath Balapatabendi studied at Ceylon Law College.
  Fact 0.392: Jagath Balapatabendi's prior position was Judge of the Court of Appeal.
  Fact 0.393: Kanagasabapathy Sripavan was born in 1952.
  Fact 0.394: Kanagasabapathy Sripavan's term began 27 March 2008.
  Fact 0.395: Kanagasabapathy Sripavan's term as chief was 30 January 2015 to 28 February 2017.
  Fact 0.396: Kanagasabapathy Sripavan was appointed by Rajapaksa.
  Fact 0.397: Kanagasabapathy Sripavan studied at Sri Lanka Law College.
  Fact 0.398: Kanagasabapathy Sripavan's prior position was Judge of the Court of Appeal.
  Fact 0.399: P.A. Ratnayake's term was 2 May 2008 to 15 February 2013, a length of 1,751 days.
  Fact 0.400: P.A. Ratnayake was appointed by Rajapaksa.
  Fact 0.401: P.A. Ratnayake studied at the University of Brussels.
  Fact 0.402: Chandra Ekanayake's term was November 2008 to 2016.
  Fact 0.403: Chandra Ekanayake was appointed by Rajapaksa.
  Fact 0.404: Chandra Ekanayake studied at Sri Lanka Law College.
  Fact 0.405: Chandra Ekanayake's prior position was President of the Court of Appeal of Sri Lanka.
  Fact 0.406: S.I. Imam was from the Central province.
  Fact 0.407: S.I. Imam's term was 9 January 2009 to 20 February 2013, a length of 1,503 days.
  Fact 0.408: S.I. Imam was appointed by Rajapaksa.
  Fact 0.409: S.I. Imam's prior position was Judge of the Court of Appeal.
  Fact 0.410: R.K.S. Suresh Chandra's term began 17 June 2010.
  Fact 0.411: R.K.S. Suresh Chandra was appointed by Rajapaksa.
  Fact 0.412: Sathya Hettige's term was 10 July 2011 to 18 April 2014, a length of 1,013 days.
  Fact 0.413: Sathya Hettige was appointed by Rajapaksa.
  Fact 0.414: Sathya Hettige studied at the University of Colombo.
  Fact 0.415: Sathya Hettige's prior position was President of the Court of Appeal of Sri Lanka.
  Fact 0.416: Priyasath Dep's term began 10 July 2011 and is ongoing.
  Fact 0.417: Priyasath Dep's term as chief began 2 March 2017.
  Fact 0.418: Priyasath Dep was appointed by Rajapaksa.
  Fact 0.419: Priyasath Dep studied at the University of Colombo and the International Institute of Social Studies.
  Fact 0.420: Priyasath Dep's prior position was Solicitor General of Sri Lanka.
  Fact 0.421: Eva Wansundera was from the North Western province.
  Fact 0.422: Eva Wansundera's term began 7 July 2012 and is ongoing.
  Fact 0.423: Eva Wansundera was appointed by Rajapaksa.
  Fact 0.424: Eva Wansundera studied at Sri Lanka Law College and the University of Leicester.
  Fact 0.425: Eva Wansundera's prior position was Attorney General of Sri Lanka.
  Fact 0.426: Mohan Peiris's term was 15 January 2013 to 28 January 2015, a length of 743 days.
  Fact 0.427: Mohan Peiris was appointed by Rajapaksa.
  Fact 0.428: Mohan Peiris studied at Sri Lanka Law College.
  Fact 0.429: Mohan Peiris's prior position was Attorney General of Sri Lanka.
  Fact 0.430: Rohini Marasinghe's term was 26 April 2013 to 2015.
  Fact 0.431: Rohini Marasinghe was appointed by Rajapaksa.
  Fact 0.432: Rohini Marasinghe studied at the University of Hartford.
  Fact 0.433: Rohini Marasinghe's prior position was Judge of the Court of Appeal.
  Fact 0.434: Buwaneka Aluwihare's term began 4 December 2013 and is ongoing.
  Fact 0.435: Buwaneka Aluwihare was appointed by Rajapaksa.
  Fact 0.436: Buwaneka Aluwihare studied at the University of London.
  Fact 0.437: Buwaneka Aluwihare's prior position was Additional Solicitor General of Sri Lanka.
  Fact 0.438: Sisira de Abrew was from the Western province.
  Fact 0.439: Sisira de Abrew's term began 7 May 2014 and is ongoing.
  Fact 0.440: Sisira de Abrew was appointed by Rajapaksa.
  Fact 0.441: Sisira de Abrew studied at Sri Lanka Law College.
  Fact 0.442: Sisira de Abrew's prior position was President of the Court of Appeal of Sri Lanka.
  Fact 0.443: Sarath de Abrew lived from 1953 to 2016.
  Fact 0.444: Sarath de Abrew's term began 7 May 2014 and ended in January 2016.
  Fact 0.445: Sarath de Abrew was appointed by Rajapaksa.
  Fact 0.446: Sarath de Abrew studied at Sri Lanka Law College.
  Fact 0.447: Sarath de Abrew's prior position was Judge of the Court of Appeal.
  Fact 0.448: Priyantha Jayawardena's term began 7 May 2014 and is ongoing.
  Fact 0.449: Priyantha Jayawardena was appointed by Rajapaksa.
  Fact 0.450: Priyantha Jayawardena studied at Sri Lanka Law College and the University of Aberdeen.
  Fact 0.451: Upali Abeyratne's term began 17 December 2014 and is ongoing.
  Fact 0.452: Upali Abeyratne was appointed by Rajapaksa.
  Fact 0.453: Upali Abeyratne's prior position was Judge of the Court of Appeal.
  Fact 0.454: Anil Goonaratne's term began 30 January 2015 and is ongoing.
  Fact 0.455: Anil Goonaratne was appointed by Sirisena.
  Fact 0.456: Anil Goonaratne studied at Sri Lanka Law College and the University of Exeter.
  Fact 0.457: Anil Goonaratne's prior position was Judge of the Court of Appeal.
  Fact 0.458: Kankanithanthri Chitrasiri's term began 3 December 2015 and is ongoing.
  Fact 0.459: Kankanithanthri Chitrasiri was appointed by Sirisena.
  Fact 0.460: Kankanithanthri Chitrasiri studied at the University of Sri Lanka and Queen Mary University of London.
  Fact 0.461: Kankanithanthri Chitrasiri's prior position was Judge of the Court of Appeal.
  Fact 0.462: Nalin Perera's term began 3 March 2016 and is ongoing.
  Fact 0.463: Nalin Perera was appointed by Sirisena.
  Fact 0.464: Nalin Perera's prior position was Judge of the Court of Appeal.
  Fact 0.465: Prasanna Sujeewa Jayawardena's term began 16 June 2016 and is ongoing.
  Fact 0.466: Prasanna Sujeewa Jayawardena was appointed by Sirisena.
  Fact 0.467: Prasanna Sujeewa Jayawardena studied at the University of Colombo.
  Fact 0.468: Prasanna Sujeewa Jayawardena's prior position was Judge of the Court of Appeal.

Retrieved items:
<item 1>
List of Justices of the Supreme Court of Sri Lanka
University of San Diego School of Law President of the Court of Appeal of Sri Lanka Andrew Somawansa North Western 28 May 2006 -- October 2008 -- -- Rajapaksa
University of Ceylon University of Nevada President of the Court of Appeal of Sri Lanka Jagath Balapatabendi Southern -- -- -- Rajapaksa Ceylon Law College
Judge of the Court of Appeal Kanagasabapathy Sripavan † 1952 -- 27 March 2008 -- present 30 January 2015 -- 28 February 2017 7003368200000000000 ♠ 3,682
7003118200000000000 ♠ 1,182 Rajapaksa Sri Lanka Law College Judge of the Court of Appeal P.A. Ratnayake 2 May 2008 -- 15 February 2013 -- 7003175100000000000 ♠
1,751 -- Rajapaksa University of Brussels Chandra Ekanayake November 2008 -- 2016 -- -- Rajapaksa Sri Lanka Law College President of the Court of Appeal of Sri
Lanka S.I.
</item 1>

<item 2>
List of Justices of the Supreme Court of Sri Lanka
760 2,554 Kotelawala 98 Thusew Samuel Fernando 2 May 1956 -- -- -- Bandaranaike Colombo Law College Solicitor General of Sri Lanka 99 Nadaraja Sinnetamby 3 May
1956 -- -- -- Bandaranaike 100 Lionel de Silva 5 November 1959 -- -- -- Dahanayake 101 Leonard de Silva 16 August 1966 -- -- -- Senanayake 102 Henry Thambiah
Northern 1906 -- 1997 1 December 1961 -- 27 May 1968 -- 2,369 -- Bandaranaike University College , Colombo Ceylon Law College University of London Commissioner
of Assize 103 Kingsley Herath 25 January 1962 -- -- -- Bandaranaike 104 Asoka Abeyesundere Southern 1906 - 1988 20 April 1962 -- 3 May 1968 -- 2,
</item 2>

<item 3>
List of Justices of the Supreme Court of Sri Lanka
450 -- Rajapaksa Sri Lanka Law College President of the Court of Appeal of Sri Lanka Sarath de Abrew 1953 -- 2016 7 May 2014 -- January 2016 -- -- Rajapaksa Sri
Lanka Law College Judge of the Court of Appeal Priyantha Jayawardena † 7 May 2014 -- present -- 7003145000000000000 ♠ 1,450 -- Rajapaksa Sri Lanka Law College
University of Aberdeen Upali Abeyratne † 17 December 2014 -- present -- 7003122600000000000 ♠ 1,226 -- Rajapaksa Judge of the Court of Appeal Anil Goonaratne †
30 January 2015 -- present -- 7003118200000000000 ♠ 1,
</item 3>

<item 4>
List of Justices of the Supreme Court of Sri Lanka
9 January - 5 June 1888 ) Jump up ^ On leave ( 25 November 1890 - February 1891 ) Jump up ^ Acting Justice ( 12 May 1903 -- 28 November 1910 ) References ( edit
) Jump up ^ Amerasinghe , A. Ranjit B ( 1986 ) , The Supreme Court of Sri Lanka : the first 185 years , Sarvodaya Book Pub . Services , ISBN 978 - 955 - 599 -
000 - 4 Jump up ^ Current to most recent page update . Jump up ^ Current to most recent page update . Jump up ^ Current to most recent page update . Jump up ^
Current to most recent page update . Jump up ^ Current to most recent page update . Jump up ^ Current to most recent page update . Jump up ^ Current to most
recent page update . Jump up ^ Current to most recent page update . Jump up ^ Current to most recent page update . Jump up ^ Current to most recent page update
. Jump up ^ Current to most recent page update . Jump up ^ Current to most recent page update .
</item 4>

<item 5>
List of Justices of the Supreme Court of Sri Lanka
Imam Central 9 January 2009 -- 20 February 2013 -- 1,503 -- Rajapaksa Judge of the Court of Appeal R.K.S. Suresh Chandra 17 June 2010 -- -- -- Rajapaksa Sathya
Hettige 10 July 2011 -- 18 April 2014 -- 1,013 -- Rajapaksa University of Colombo President of the Court of Appeal of Sri Lanka Priyasath Dep † 10 July 2011 --
present 02 March 2017 - present -- 7003248200000000000 ♠ 2,482 -- Rajapaksa University of Colombo International Institute of Social Studies Solicitor General of
Sri Lanka Eva Wansundera † North Western 7 July 2012 -- present -- 7003211900000000000 ♠ 2,
</item 5>

<item 6>
List of Justices of the Supreme Court of Sri Lanka
Kulatunge -- -- -- G.P.S. de Silva -- 1991 -- 1999 Sarath N. Silva 1995 -- 16 September 1999 16 September 1999 -- 7 June 2009 3,552 Kumaratunga Sri Lanka Law
College University of Brussels President of the Court of Appeal of Sri Lanka Shirani Bandaranayake North Western 1958 - 30 October 1996 -- 13 January 2013 28
January 2015 -- 29 January 2015 18 May 2011 -- 13 January 2013 28 January 2015 -- 29 January 2015 5,919 + 1 606 + 1 Kumaratunga University of Colombo University
of London Lawyer C.V. Vigneswaran Western 1939 - March 2001 -- October 2004 -- -- Kumaratunga University of Ceylon Ceylon Law College Judge of the Court of
Appeal Asoka de Silva 1946 - 1 August 2001 -- 17 May 2011 8 June 2009 -- 17 May 2011 3,
</item 6>

<item 7>
List of Justices of the Supreme Court of Sri Lanka
576 708 Kumaratunga University of Peradeniya University of Colombo University of Illinois at Urbana -- Champaign President of the Court of Appeal of Sri Lanka
Nihal Jayasinghe 19 February 2003 -- 29 February 2008 -- 1,836 -- Kumaratunga University of Colombo Judge of the Court of Appeal Nimal Dissanayake -- 23 April
2008 -- -- Kumaratunga Shiranee Tilakawardane 19 February 2003 - 5 April 2014 -- 1,901 -- Kumaratunga Sri Lanka Law College President of the Court of Appeal of
Sri Lanka Nimal Gamini Amaratunga January 2005 -- March 2014 -- -- Kumaratunga University of Colombo International Maritime Law Institute Judge of the Court of
Appeal Saleem Marsoof February 2005 -- 2014 -- -- Kumaratunga University of Colombo ,
</item 7>

<item 8>
List of Justices of the Supreme Court of Sri Lanka
List of justices of the Supreme Court of Sri Lanka - wikipedia List of justices of the Supreme Court of Sri Lanka Jump to : navigation , search Shirani
Bandaranayake was the 43rd Chief Justice of Sri Lanka and the first and only woman to hold the position . List of Justices of the Supreme Court of Sri Lanka In
this list , justices are placed in the order in which they took the judicial oath of office and thereby started their term of office . While many of the
justices ' positions prior to appointment are simply listed as `` lawyer '' , many had part - time positions , such as teaching , or acted as counsel to various
levels of government . Contents ( hide ) 1 Justices 2 See also 3 Notes 4 References 5 Bibliography Justices ( edit ) † Denotes current justices Began as
Provisional or Acting Puisne Justice ♠ Tenure demoted to de facto † Died in office No .
</item 8>

<item 9>
List of Justices of the Supreme Court of Sri Lanka
182 -- Sirisena Sri Lanka Law College University of Exeter Judge of the Court of Appeal Kankanithanthri Chitrasiri † 3 December 2015 -- present --
7002875000000000000 ♠ 875 -- Sirisena University of Sri Lanka Queen Mary University of London Judge of the Court of Appeal Nalin Perera † 3 March 2016 --
present -- 7002784000000000000 ♠ 784 -- Sirisena Judge of the Court of Appeal Prasanna Sujeewa Jayawardena † 16 June 2016 -- present -- 7002679000000000000 ♠
679 -- Sirisena University of Colombo Judge of the Court of Appeal See also ( edit ) List of Chief Justices of Sri Lanka List of Justices of the Supreme Court
of Sri Lanka by court composition Notes ( edit ) Jump up ^ Provisional Chief Justice Jump up ^ On leave ( 1 January - 28 April 1871 ) Jump up ^ Acting Chief
Justice ( 1 - 10 October 1879 ,
</item 9>

<item 10>
List of Justices of the Supreme Court of Sri Lanka
Jump up ^ Current to most recent page update . Bibliography ( edit ) Amerasinghe , A.R.B. ( 1986 ) . The Supreme Court of Sri Lanka : the first 185 years .
Ratmalana , Sri Lanka : Sarvodaya Book Pub . Services . ISBN 955599000X . ( hide ) Supreme Court of Sri Lanka The Court Decisions Procedure History Court
Building Current membership Chief Justice Kanagasabapathy Sripavan Puisne Justices Priyasath Dep Eva Wansundera Buwaneka Aluwihare Sisira De Abrew Priyantha
Jayawardena Upaly Abeyratne Anil Goonaratne K.T.
</item 10>
=== END ITEM id=64a7077da2bee01e ===

=== ITEM id=6c17e1bb28df7b93 ===
Gold sentences and facts:
Sentence 0: State and Territory Capitals of Australia Jurisdiction Capital City Population State / Territory Population Date of statehood Capital since Image Australia and Australian Capital Territory Canberra 435,019 403,468 Must remain a territory as per s. 125 of the Australian Constitution 1913 View of Civic from Mount Ainslie , with Telstra Tower in the background New South Wales Sydney 5,029,768 7,759,274 1788 1788 Skyline of the Sydney central business district Victoria Melbourne 4,725,316 6,179,249 1851 1851 The Melbourne skyline on the Yarra River Queensland Brisbane 2,360,241 4,848,877 1859 1860 Brisbane 's CBD , with the Story Bridge in the foreground Western Australia Perth 2,022,044 2,558,951 1829 1829 View of Perth CBD skyline South Australia Adelaide 1,324,279 1,713,054 1836 1836 View of Adelaide Skyline . Tasmania Hobart 224,462 517,588 1825 1826 View of the Hobart downtown district and Mount Wellington from Constitution Dock Northern Territory Darwin 145,916 245,740 Has not attained Statehood 1911 View of Darwin CBD
  Fact 0.0: Canberra is the capital city of the Australian Capital Territory.
  Fact 0.1: Canberra has a population of 435,019.
  Fact 0.2: The Australian Capital Territory has a population of 403,468.
  Fact 0.3: The Australian Capital Territory must remain a territory as per s. 125 of the Australian Constitution.
  Fact 0.4: Canberra has been the capital since 1913.
  Fact 0.5: There is an image of a view of Civic from Mount Ainslie, with Telstra Tower in the background, for Canberra.
  Fact 0.6: Sydney is the capital city of New South Wales.
  Fact 0.7: Sydney has a population of 5,029,768.
  Fact 0.8: New South Wales has a population of 7,759,274.
  Fact 0.9: New South Wales attained statehood in 1788.
  Fact 0.10: Sydney has been the capital since 1788.
  Fact 0.11: There is an image of the Sydney central business district skyline for Sydney.
  Fact 0.12: Melbourne is the capital city of Victoria.
  Fact 0.13: Melbourne has a population of 4,725,316.
  Fact 0.14: Victoria has a population of 6,179,249.
  Fact 0.15: Victoria attained statehood in 1851.
  Fact 0.16: Melbourne has been the capital since 1851.
  Fact 0.17: There is an image of the Melbourne skyline on the Yarra River for Melbourne.
  Fact 0.18: Brisbane is the capital city of Queensland.
  Fact 0.19: Brisbane has a population of 2,360,241.
  Fact 0.20: Queensland has a population of 4,848,877.
  Fact 0.21: Queensland attained statehood in 1859.
  Fact 0.22: Brisbane has been the capital since 1860.
  Fact 0.23: There is an image of Brisbane's CBD, with the Story Bridge in the foreground, for Brisbane.
  Fact 0.24: Perth is the capital city of Western Australia.
  Fact 0.25: Perth has a population of 2,022,044.
  Fact 0.26: Western Australia has a population of 2,558,951.
  Fact 0.27: Western Australia attained statehood in 1829.
  Fact 0.28: Perth has been the capital since 1829.
  Fact 0.29: There is an image of the Perth CBD skyline for Perth.
  Fact 0.30: Adelaide is the capital city of South Australia.
  Fact 0.31: Adelaide has a population of 1,324,279.
  Fact 0.32: South Australia has a population of 1,713,054.
  Fact 0.33: South Australia attained statehood in 1836.
  Fact 0.34: Adelaide has been the capital since 1836.
  Fact 0.35: There is an image of the Adelaide skyline for Adelaide.
  Fact 0.36: Hobart is the capital city of Tasmania.
  Fact 0.37: Hobart has a population of 224,462.
  Fact 0.38: Tasmania has a population of 517,588.
  Fact 0.39: Tasmania attained statehood in 1825.
  Fact 0.40: Hobart has been the capital since 1826.
  Fact 0.41: There is an image of the Hobart downtown district and Mount Wellington from Constitution Dock for Hobart.
  Fact 0.42: Darwin is the capital city of the Northern Territory.
  Fact 0.43: Darwin has a population of 145,916.
  Fact 0.44: The Northern Territory has a population of 245,740.
  Fact 0.45: The Northern Territory has not attained statehood.
  Fact 0.46: Darwin has been the capital since 1911.
  Fact 0.47: There is an image of the Darwin CBD for Darwin.

Retrieved items:
<item 1>
Foreign relations of Australia
Public Service Women Government leaders Government ministers Economy Agriculture Dollar ( currency ) Energy Gross state product Home ownership Public housing
Household income Manufacturing Media Mining Poverty Reserve Bank Stock Exchange Superannuation Taxation Telecommunications Tourism Transportation Welfare system
Society Crime Demographics Education Ethnic groups Healthcare Homelessness Immigration Languages Religion Women Culture Architecture Art Arts Australian English
Cinema Cuisine Dance Literature Music Public holidays Radio Sport Symbols Television Theatre Outline Index Book Portal Politics of Australia Commonwealth
Monarch Governor - General Prime Minister Cabinet ( Shadow Cabinet ) Executive Council Ministry Foreign relations Parliament House of Representatives Senate
Opposition Leader High Court Lower courts Constitution Statute of Westminster Australia Act Federal elections pre-1969 1969 1972 1977 1980 1984 1993 1998 2007
2013 2016 next by - elections State / Territory governments Governors and Administrators Premiers and Chief Ministers Parliaments and Assemblies NSW Vic Qld WA
SA Tas ACT NT State / Territory elections Vic 2014 SA 2014 Tas 2014 NSW 2015 ACT 2016 NT 2016 WA 2017 Qld 2017 Vic 2018 SA 2018 Tas 2018 NSW 2019 ACT 2020 NT
2020 WA 2021
</item 1>

<item 2>
List of Australian capital cities
125 of the Australian Constitution 1913 View of Civic from Mount Ainslie , with Telstra Tower in the background New South Wales Sydney 5,029,768 7,759,274 1788
1788 Skyline of the Sydney central business district Victoria Melbourne 4,725,316 6,179,249 1851 1851 The Melbourne skyline on the Yarra River Queensland
Brisbane 2,360,241 4,848,877 1859 1860 Brisbane 's CBD , with the Story Bridge in the foreground Western Australia Perth 2,022,044 2,558,951 1829 1829 View of
Perth CBD skyline South Australia Adelaide 1,324,279 1,713,054 1836 1836 View of Adelaide Skyline . Tasmania Hobart 224,462 517,588 1825 1826 View of the Hobart
downtown district and Mount Wellington from Constitution Dock Northern Territory Darwin 145,916 245,740 Has not attained Statehood 1911 View of Darwin CBD Notes
( edit ) Jump up ^ Although the ACT has its own government , it remains a territory ultimately under Commonwealth rule .
</item 2>

<item 3>
List of Australian capital cities
Jump up ^ in 1911 , South Australia transferred responsibility for governing the Northern Territory to the Commonwealth Government of Australia . It was granted
self - governance in 1978 , however the Northern Territory is still considered a territory under Commonwealth rule , not a state . References ( edit ) Jump up ^
Norfolk Island - Kingston http://www.pitcairners.org/vt_kingston.html Norfolk Island 's Home on the Web Jump up ^
http://www.abs.gov.au/AUSSTATS/abs@.nsf/Lookup/3218.0Main+Features12016?OpenDocument Jump up ^ http://www.abs.gov.au/AUSSTATS/abs@.nsf/DetailsPage/3218.
</item 3>

<item 4>
Federalism
The Australian continent was colonised by the United Kingdom in 1788 , which subsequently established six , eventually self - governing , colonies there . In
the 1890s the governments of these colonies all held referendums on becoming a unified , self - governing `` Commonwealth '' within the British Empire . When
all the colonies voted in favour of federation , the Federation of Australia commenced , resulting in the establishment of the Commonwealth of Australia in 1901
. The model of Australian federalism adheres closely to the original model of the United States of America , although it does so through a parliamentary
Westminster system rather than a presidential system . Brazil ( edit ) Brazil is a union of 26 states and its federal district , which is the site of the
federal capital , Brasília . See also : States of Brazil In Brazil , the fall of the monarchy in 1889 by a military coup d'état led to the rise of the
presidential system , headed by Deodoro da Fonseca .
</item 4>

<item 5>
List of Australian capital cities
List of Australian capital cities - wikipedia List of Australian capital cities Jump to : navigation , search There are eight capital cities in Australia , each
of which function as the seat of government for the state or territory in which they are located . Melbourne was the initial capital following the 1901
Federation of Australia . In 1913 , the seat of national government was moved to the newly created city of Canberra , which continues to serve as the national
capital . Each capital city hosts the judicial , administrative and legislative functions for their jurisdiction . In the case of the states and internal
territories , their capital cities also happen to be the most populous city in their respective jurisdiction . The Australian external territory of Norfolk
Island has its official capital at Kingston , although this acts merely as the administrative centre of government ; its de facto capital is Burnt Pine .
</item 5>

<item 6>
List of Australian capital cities
WESTERN AUSTRALIA NORTHERN TERRITORY SOUTH AUSTRALIA QUEENSLAND NEW SOUTH WALES VICTORIA TASMANIA Perth Adelaide Melbourne Canberra ( ACT ) Sydney Brisbane
Hobart Darwin State and Territory Capitals of Australia Jurisdiction Capital City Population State / Territory Population Date of statehood Capital since Image
Australia and Australian Capital Territory Canberra 435,019 403,468 Must remain a territory as per s.
</item 6>

<item 7>
List of Australian capital cities
02016?OpenDocument External links ( edit ) Capital cities of Australia National and ACT Canberra NSW Sydney NT Darwin QLD Brisbane SA Adelaide TAS Hobart VIC
Melbourne WA Perth List of cities in Australia Australia articles History Timeline Bibliography Prehistory Archaeology European Exploration Territorial
evolution 1788 -- 1850 1851 -- 1900 1901 -- 1945 Since 1945 By topic Constitutional Diplomatic Economic Federation Immigration Indigenous Military Monarchy
Railway Geography Climate Continent Deserts Environment issues Earthquakes Flora Fauna Forests Geology Islands Mountains Regions Protected areas Rivers
Subdivisions States and Territories Capitals Cities Politics Constitution Courts Elections Donations Electoral system Parties Federal budget Foreign relations
Government Governor - General Human rights Intersex LGBT Transgender Intelligence and security Law Constitution Judiciary Enforcement Military Monarchy National
debt Parliament Public Service Women Government leaders Government ministers Economy Agriculture Dollar ( currency ) Energy Gross state product Home ownership
Public housing Household income Manufacturing Media Mining Poverty Reserve Bank Stock Exchange Superannuation Taxation Telecommunications Tourism Transportation
Welfare system Society Crime Demographics Education Ethnic groups Healthcare Homelessness Immigration Languages Religion Women Culture Architecture Art Arts
Australian English Cinema Cuisine Dance Literature Music Public holidays Radio Sport Symbols Television Theatre Outline Index Book Portal Retrieved from ``
https://en.wikipedia.
</item 7>

<item 8>
Culture of Australia
Subdivisions States and Territories Capitals Cities Politics Constitution Courts Elections Donations Electoral system Parties Federal budget Foreign relations
Government Governor - General Human rights Intersex LGBT Transgender Intelligence and security Law Constitution Judiciary Enforcement Military Monarchy National
debt Parliament Public Service Women Government leaders Government ministers Economy Agriculture Dollar ( currency ) Energy Gross state product Home ownership
Public housing Household income Manufacturing Media Mining Poverty Reserve Bank Stock Exchange Superannuation Taxation Telecommunications Tourism Transportation
Welfare system Society Crime Demographics Education Ethnic groups Healthcare Homelessness Immigration Languages Religion Women Culture Architecture Art Arts
Australian English Cinema Cuisine Dance Literature Music Public holidays Radio Sport Symbols Television Theatre Outline Index Book Portal Culture of Oceania
Sovereign states Australia Federated States of Micronesia Fiji Kiribati Marshall Islands Nauru New Zealand Palau Papua New Guinea Samoa Solomon Islands Tonga
Tuvalu Vanuatu Associated states of New Zealand Cook Islands Niue Dependencies and other territories American Samoa Christmas Island Cocos ( Keeling ) Islands
Easter Island French Polynesia Guam Hawaii New Caledonia Norfolk Island Northern Mariana Islands Pitcairn Islands Tokelau Wallis and Futuna Retrieved from ``
https://en.wikipedia.org/w/index.
</item 8>

<item 9>
List of Australian capital cities
wikipedia.org/w/index.php?title=List_of_Australian_capital_cities&oldid=813441772 '' Categories : Australian capital cities Demographics of Australia Lists of
capitals of country subdivisions Lists of cities in Australia Talk About Wikipedia Languages Bahasa Indonesia ქართული Македонски Bahasa Melayu Norsk Português
Русский தமிழ் اردو Edit links This page was last edited on 3 December 2017 , at 19 : 08 . Text is available under the Creative Commons Attribution - ShareAlike
License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the
Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 9>

<item 10>
Prime Minister of Australia
Caretaker government Court of Disputed Returns Locations Parliament House , Melbourne Old Parliament House Parliament House , Canberra Politics of Australia
Commonwealth Monarch Governor - General Prime Minister Cabinet ( Shadow Cabinet ) Executive Council Ministry Foreign relations Parliament House of
Representatives Senate Opposition Leader High Court Lower courts Constitution Statute of Westminster Australia Act Federal elections pre-1969 1969 1972 1977
1980 1984 1990 1993 1998 2001 2007 2013 2016 next by - elections State / Territory governments Governors and Administrators Premiers and Chief Ministers
Parliaments and Assemblies NSW Vic Qld WA SA Tas ACT NT State / Territory elections Vic 2014 NSW 2015 ACT 2016 NT 2016 WA 2017 Qld 2017 Tas 2018 SA 2018 Vic
2018 NSW 2019 ACT 2020 NT 2020 WA 2021 Qld 2020 Tas 2022 SA 2022 Timeline of Elections Amalgamated Timeline Local government NSW Vic Qld WA SA Tas NT Political
parties Coalition ( Liberal , National , Liberal National , Country Liberal ) Conservatives Greens Hinch Katter Labor Liberal Democrat One Nation Xenophon Other
</item 10>
=== END ITEM id=6c17e1bb28df7b93 ===

=== ITEM id=3fc2acee8f831b62 ===
Gold sentences and facts:
Sentence 0:  It has its offices in New Roc City in New Rochelle, New York.
  Fact 0.0: An entity has its offices in New Roc City in New Rochelle, New York.
Sentence 1: New Roc City, also known as New Rochelle Center, is an entertainment, retail and residential complex in the Downtown section of the city of New Rochelle in Westchester County, New York.
  Fact 1.0: New Roc City is also known as New Rochelle Center.
  Fact 1.1: New Roc City is an entertainment complex.
  Fact 1.2: New Roc City is a retail complex.
  Fact 1.3: New Roc City is a residential complex.
  Fact 1.4: New Roc City is in the Downtown section of the city of New Rochelle.
  Fact 1.5: New Rochelle is in Westchester County, New York.

Retrieved items:
<item 1>
New Jersey Japanese School
The New Jersey Japanese School (ニュージャージー日本人学校 , "Nyūjājī Nihonjin Gakkō" , NJJS) is a Japanese school located in Oakland, New Jersey, United States in the New
York City metropolitan area.

 It is one of the two Japanese day schools operated by the Japanese Educational Institute of New York (JEI; ニューヨーク日本人教育審議会 "Nyūyōku Nihonjin Kyōiku Shingi
Kai"), a nonprofit organization which also operates two Japanese weekend school systems in the New York City area.
</item 1>

<item 2>
Princeton Community Japanese Language School
The Princeton Community Japanese Language School (PCJLS; プリンストン日本語学校 "Purinsuton Nihongo Gakkō") is a Japanese weekend school in the Princeton, New Jersey area.

 It holds weekend Japanese classes for Japanese citizen children abroad to the standard of the Ministry of Education, Culture, Sports, Science and Technology
(MEXT), and it also has classes for people with Japanese as a second language.
</item 2>

<item 3>
Standard Star Building
The Standard Star Building is a historic commercial structure located in the Downtown section of New Rochelle, Westchester County, New York.

 The building, designed by architect Lawrence J. Barnard, was completed in 1924 and is an architecturally significant example of the Italian Renaissance style
in New Rochelle.

 Although it has been altered, these changes occurred only on the Le Count Place façade and the interior of the building.

 The original Standard Star building exterior remains largely unchanged.

 It is further historically significant for its association with a long-published New Rochelle newspaper covering life in New Rochelle.
</item 3>

<item 4>
New Rochelle Walk of Fame
The New Rochelle Walk of Fame was installed in 2011 in Ruby Dee Park at Library Green, located in the downtown section of the city of New Rochelle in
Westchester County, New York.

 The "walk" is a tribute to some of New Rochelle's most notable residents from throughout its 325-year history.

 It was created and funded by former resident Roderick Kennedy, Jr., working in partnership with the City of New Rochelle and the New Rochelle Business
Improvement District.
</item 4>

<item 5>
Ware's Department Store
Ware’s Department Store is a historic building located in the city of New Rochelle in Westchester County, New York and is significant for both architectural and
commercial reasons.

 Ware's was Westchester’s first and, for many years, largest department store, and was prominently located on New Rochelle’s fashionable Main Street.

 The store operated from 1881 to the late 1930s, when the property was sold to the retailer Bloomingdale's to serve as their first suburban department store
location.

 Not only was Ware's a key place in New Rochelle during its 20th-century boom years, its founder and owner, Howard R. Ware was a leading figure in the rapidly
growing community as well.

 Ware first moved to New Rochelle from Massachusetts at the age of 13 and began to work as a clerk.

 In 1881 he became partner in the firm of Ware & Sheffield, which eventually became a stock company in 1913.

 renamed He was a director and vice president of the National City Bank of New Rochelle, a founder and first president of the local Y.M.C.A. from 1899 to 1916,
and an active member of St.
</item 5>

<item 6>
90 West Street
90 West Street (alternatively West Street Building) is a building in Lower Manhattan, New York City.

 It was designed by architect Cass Gilbert and structural engineer Gunvald Aus for the West Street Improvement Corporation.

 When completed in 1907, the building's Gothic styling and ornamentation served to emphasize its 23-story height, and foreshadowed Gilbert's later work on the
Woolworth Building.

 Originally built as an office building, the main tenant was the Delaware, Lackawanna and Western Railroad and the top floor was occupied by Garret's
Restaurant, which advertised itself as the "world's highest restaurant".
</item 6>

<item 7>
Saddle Rock Elementary School
Saddle Rock Elementary School or simply "Saddle Rock" is an elementary school, comprising grades Kindergarten through 5.

 It is a public school located in Great Neck, New York, USA as part of the Great Neck School District.

 The school has been recognized by the Blue Ribbon Schools Program.
</item 7>

<item 8>
Random House Tower
The Random House Tower, also known as the Park Imperial Apartments, is a 52-story mixed-use tower in New York City, United States, that is used as the
headquarters of book publisher Random House and a luxury apartment complex.

 The book publisher entrance is on Broadway and goes up to 27 floors, while the apartment complex entrance is on West 56th Street.
</item 8>

<item 9>
200 West Street
200 West Street is the global headquarters of the Goldman Sachs investment banking firm.

 The building is a 749 ft , 44-story building located on West Street, between Vesey and Murray Streets in Lower Manhattan.

 It is adjacent to the World Financial Center and the Conrad Hotel, the Verizon Building to the east across West Street, and diagonally opposite the World Trade
Center.

 It is the only office building in Battery Park City north of the World Financial Center.
</item 9>

<item 10>
Montefiore New Rochelle Hospital
Montefiore New Rochelle Hospital (formerly Sound Shore Medical Center) is a community-based, teaching hospital located at 16 Guion Place in the city of New
Rochelle, in Westchester County, New York, and affiliated with the Albert Einstein College of Medicine.

 The hospital opened in 1892 as New Rochelle Hospital.

 On November 6, 2013, Sound Shore was acquired by the Bronx-based Montefiore Medical Center, the University Hospital for the Albert Einstein College of
Medicine, was renamed Montefiore New Rochelle Hospital, and became part of the Montefiore Health System.
</item 10>

<item 11>
Americana Manhasset
International fashion designer labels and luxury goods companies—Hermes, Dior, Cartier, Bottega Veneta, Chanel, Fendi, Gucci, Louis Vuitton, MaxMara, Celine,
Tiffany & Co., and Prada—maintain a total of more than 60 retail stores and restaurants on a 220000 sqft site surrounded by gardens designed by Oheme van
Sweden.

 Peter Marino is Americana Manhasset's master architect.
</item 11>

<item 12>
888 7th Avenue
888 7th Avenue is a 628 ft (191m) tall modern-style office skyscraper in Midtown Manhattan which was completed in 1969 and has 46 floors.

 Emery Roth & Sons designed the building, which is tied with Central Park Place for the 65th tallest building in New York City.

 It currently carries the Vornado Realty Trust corporate headquarters.

 Previously known as the Arlen Building, its namesake being the company responsible for its construction, Arlen Realty & Development Corporation.

 The Red Eye Grill is located in the building at street level.
</item 12>

<item 13>
New Roc City
New Roc City, also known as New Rochelle Center, is an entertainment, retail and residential complex in the Downtown section of the city of New Rochelle in
Westchester County, New York.

 It is located at 33 LeCount Place, between Main Street North and Main Street South.

 The center was built on the site of the former New Rochelle Mall which closed in 1992.
</item 13>

<item 14>
Miracle Mile (Manhasset)
The Miracle Mile is a prominent shopping district in Manhasset on the North Shore of Long Island in Nassau County, New York.

 The area along Northern Boulevard is well known for its high-end premium open-air shopping center, the Americana Manhasset.
</item 14>

<item 15>
Westchester Avenue (NYW&amp;B station)
Westchester Avenue is a former railroad station located in the borough of the Bronx in New York City, partially suspended over Amtrak's busy Northeast Corridor
line.

 It was built in 1908 with rich terra cotta detailing to a design by Cass Gilbert, who would later employ similar terra cotta detailing in his 1910 design for
the Woolworth Building.

 Train service to the station ceased in 1937, and as of 2014 the station was a ruin in poor condition.
</item 15>

<item 16>
Great Neck School District
The Great Neck School District is a comprehensive community public school district primarily serving students in Great Neck, New York.

 It also serves students in some parts of Manhasset and New Hyde Park.

 It is Union Free School District Number 7 in the Town of North Hempstead, Nassau County, New York, United States, on Long Island.
</item 16>

<item 17>
New Rochelle Harbor (Long Island Sound)
New Rochelle Harbor is the name of a harbor located along Long Island Sound in the city of New Rochelle in Westchester County, New York.

 The Davenport Neck peninsula off the mainland divides New Rochelle's waterfront into two bays; the westerly referred to as New Rochelle Harbor and the easterly
as Echo Bay.
</item 17>

<item 18>
Japanese Weekend School of New York
The Japanese Weekend School of New York (JWSNY; ニューヨーク "Nyūyōku Hoshū Jugyō Kō") is a Japanese supplementary school in the New York City metropolitan area.

 It has its offices in New Roc City in New Rochelle, New York.

 The Japanese Educational Institute of New York (JEI; ニューヨーク日本人教育審議会 "Nyūyōku Nihonjin Kyōiku Shingi Kai") manages the school system, and the JWSNY is one of
its two weekend school systems.

 The JEI also operates two Japanese day schools in the New York area.
</item 18>

<item 19>
Riverton, New York
However, only a small portion of this was built along Scottsville-West Henrietta Rd.

 Created as part of the community were Riverton Knolls, a moderately priced townhouse subdivision, the Riverton Golf Club, a small 9-hole golf course, and the
Riverton Park, which included a playground, baseball diamond, river front benches, walking trail, and a volleyball court.

 Also nestled in a bend in the Genesee was a 28 acre forested nature park.
</item 19>

<item 20>
Church of St. Ignatius Loyola (New York City)
Ignatius's School on the north midblock location of 84th Street behind the church and the high school of Loyola School (also 980 Park Avenue) at the northwest
corner of Park Avenue and 83rd Street.

 In addition, another Jesuit high school, Regis High School (55 E 84th Street), occupies the midblock location on the north side of 84th Street.

 The church was added to the National Register of Historic Places on July 24, 1980.
</item 20>
=== END ITEM id=3fc2acee8f831b62 ===

=== ITEM id=3ad0b3fd29ca1e5e ===
Gold sentences and facts:
Sentence 0:  The area along Northern Boulevard is well known for its high-end premium open-air shopping center, the Americana Manhasset.
  Fact 0.0: The area along Northern Boulevard is well known for its high-end premium open-air shopping center.
  Fact 0.1: The high-end premium open-air shopping center is named the Americana Manhasset.
Sentence 1: International fashion designer labels and luxury goods companies—Hermes, Dior, Cartier, Bottega Veneta, Chanel, Fendi, Gucci, Louis Vuitton, MaxMara, Celine, Tiffany & Co., and Prada—maintain a total of more than 60 retail stores and restaurants on a 220000 sqft site surrounded by gardens designed by Oheme van Sweden.
  Fact 1.0: Hermes, Dior, Cartier, Bottega Veneta, Chanel, Fendi, Gucci, Louis Vuitton, MaxMara, Celine, Tiffany & Co., and Prada are international fashion designer labels and luxury goods companies.
  Fact 1.1: These companies maintain a total of more than 60 retail stores and restaurants.
  Fact 1.2: These stores and restaurants are on a 220000 sqft site.
  Fact 1.3: The 220000 sqft site is surrounded by gardens.
  Fact 1.4: The gardens surrounding the site were designed by Oheme van Sweden.

Retrieved items:
<item 1>
Old Country Road
Old Country Road is a major east–west thoroughfare through central Nassau County and extending into western Suffolk County on Long Island, New York.

 It serves many of the major shopping centers in central Nassau County including Roosevelt Field Mall.

 The road also forms part of the border between the towns of Hempstead and North Hempstead.

 In Nassau County, Old Country Road is county-maintained as the unsigned County Route 25 (CR 25) west of Round Swamp Road.
</item 1>

<item 2>
245 Park Avenue
245 Park Avenue (formerly American Tobacco Company Building, American Brands Building and Bear Stearns Building) is a 648-ft (198 m) tall skyscraper in New York
City, New York.

 It was completed in 1967 and has 48 floors (1.7 million square feet).

 Shreve, Lamb and Harmon designed the building.

 The Building Owners and Managers Association awarded the 2000/2001 Pinnacle Award to 245 Park Avenue.

 The site used to be occupied by the second Grand Central Palace exhibition hall, which was demolished in 1964 to make way for 245 Park Avenue.
</item 2>

<item 3>
The Denver Dry Goods Company
The Denver Dry Goods Company, also known as "The Denver", was established in Denver, Colorado in 1879 by Michael.

 J. McNamara and L.H. Flanders as M.J. McNamara & Company and later The McNamara Dry Goods Company.

 The beginnings of the company can be traced back to 1876 when they had both worked as clerks at another dry goods store in Denver.

 In 1877, McNamara left that store and formed a partnership with Edgar H. Drew.

 After two years, Drew left and L. H. Flanders came on as co-owner.

 In 1893, McNamara turned the store's ownership over to Dennis Sheedy and Charles Kountz and in 1894, the company was reorganized under the name, "Denver Dry
Goods Company".

 For a while it was claimed to be the largest department store west of Chicago.

 A description on one postcard from 1916 read: "The Largest Store in the Central West, 400 Feet long-Seven Acres Floor Area, 1,200 Employees, A $1,500,000
Stock, 15th to 16th on California Street Denver Colorado".
</item 3>

<item 4>
Mike Long (American businessman)
Mike Long is an American business man, former CEO of several public companies, and currently a founding partner of Sulgrave Partners LLC.

 He served as the President and Chief Executive Officer of Continuum, an Austin, Texas IT consulting company, from 1991 to 1997, having started with Continuum
as a Director in 1983.

 In 1997, Long was named CEO of Healtheon Corporation (now WebMD), succeeding former CEO David Schnell.

 Long oversaw Healtheon's initial public offering, traveling between Europe and the United States to woo investors.

 Long was able to secure the required investment funds, and saw Healtheon's stock price rise from $8 to a high of $120.

 In 2002, Long was recruited to fix the financial struggles of Move, Inc., a company plagued by more than $4 billion in lawsuits and hemorrhaging tens of
millions of dollars a quarter.

 As Chief Executive Officer, Long was able to revive Homestore, Inc., by changing the business model, rebranding the company as Move, Inc. and returning it to
profitability.
</item 4>

<item 5>
Bumble and bumble
Bumble and bumble Products, LLC is one of 27 brands owned by Estée Lauder Companies, Inc.

 It was founded as a New York City hair salon in 1977 by hairdresser and entrepreneur Michael Gordon.

 The company operates two flagship salons in Manhattan: a midtown location on East 56th Street and on the top two floors of The House of Bumble in the
Meatpacking District.
</item 5>

<item 6>
Sunset Strip
Sunset Strip is the mile-and-a-half (2.4 km) stretch of Sunset Boulevard that passes through West Hollywood, California.

 It extends from West Hollywood's eastern border with Hollywood at Crescent Heights Boulevard to its western border with Beverly Hills at Sierra Drive.

 Sunset Strip is probably the best-known portion of Sunset Boulevard, with boutiques, restaurants, rock clubs, and nightclubs.

 It is also known for its array of huge, colorful billboards.
</item 6>

<item 7>
New Roc City
New Roc City, also known as New Rochelle Center, is an entertainment, retail and residential complex in the Downtown section of the city of New Rochelle in
Westchester County, New York.

 It is located at 33 LeCount Place, between Main Street North and Main Street South.

 The center was built on the site of the former New Rochelle Mall which closed in 1992.
</item 7>

<item 8>
St. Mary's High School (Manhasset, New York)
Saint Mary's High School is a private Catholic high school in Manhasset, New York.

 St. Mary's parish is part of the Roman Catholic Diocese of Rockville Centre yet the High School serves families of the Roman Catholic Archdiocese of New York,
the Diocese of Brooklyn and the Diocese of Rockville Centre.

 It is located off Northern Boulevard at 51 Clapham Avenue, Manhasset, near the Miracle Mile.

 St. Mary's Men's Varsity Ice Hockey is the all-time leader in State Championships.
</item 8>

<item 9>
Concord watch
Concord Watch Company is a Swiss luxury goods company that is part of the Movado group that owns Movado, Ebel, ESQ, Coach and Hugo Boss.

 Founded in 1908, Concord was purchased in 1970 by the North American Watch Company, which also distributed the Piaget and Corum lines of watches.

 From the late 1970s to the late 1980s, Concord produced what would become some of the most marketed and respected luxury quartz watches on the market.

 Concord watches became recognized in large cities as status symbols and were noted for their innovation and design.

 Flagship quartz models such as the Concord Centurion and Concord Delirium ranged from $2,000 to $20,000 surpassing the price of base automatic Rolex, Cartier
and Omega wristwatches.

 By the 1990s Concord watches fell out of style and grew obsolete amidst the re-branding of the company.

 While the brand still exists today, it never regained its market position nor visibility that it once had.
</item 9>

<item 10>
Estée Lauder Companies
The Estée Lauder Companies Inc. ( ) is an American manufacturer and marketer of prestige skincare, makeup, fragrance and hair care products.

 The company owns a diverse portfolio of brands, distributed internationally through retail channels and digital commerce, and has its headquarters in Midtown
Manhattan, New York City.
</item 10>

<item 11>
Miracle Mile (Manhasset)
The Miracle Mile is a prominent shopping district in Manhasset on the North Shore of Long Island in Nassau County, New York.

 The area along Northern Boulevard is well known for its high-end premium open-air shopping center, the Americana Manhasset.
</item 11>

<item 12>
MiMA (building)
MiMA, which stands for "Middle of Manhattan", is a mixed-use building located at 450 West 42nd Street between Dyer and 10th Avenues in the Hell's Kitchen
neighborhood of Manhattan, New York City.

 Ground was broken in 2007 and topping out occurred in early August 2010.

 It was designed by the Miami-based architecture firm of Arquitectonica, and has 43 floors of luxury rentals on floors 7 to 50, twelve floors of condominiums on
floors 51 to 63, and a Yotel hotel on the lower levels.

 The building's height is 204 meters (670 feet).
</item 12>

<item 13>
Mouawad
Mouawad is a privately held Swiss and Emirati luxury goods company that makes fashion accessories, jewelry and retail company that sources diamonds and
gemstones, designs, manufacturers, and sells jewelry collections, objects of art, and luxury watches.

 The firm has headquarters in Geneva, Switzerland, with a Middle East headquarters at Jumeirah Lakes Towers in Dubai.

 Founded in 1891 in Beirut, Lebanon by David Mouawad, the firm is now led by 4th generation co-guardians Fred Mouawad, Alain Mouawad and Pascal Mouawad.

 The firm's jewelry and watch design and manufacturing divisions are located in Switzerland and Asia Pacific.
</item 13>

<item 14>
Americana Manhasset
International fashion designer labels and luxury goods companies—Hermes, Dior, Cartier, Bottega Veneta, Chanel, Fendi, Gucci, Louis Vuitton, MaxMara, Celine,
Tiffany & Co., and Prada—maintain a total of more than 60 retail stores and restaurants on a 220000 sqft site surrounded by gardens designed by Oheme van
Sweden.

 Peter Marino is Americana Manhasset's master architect.
</item 14>

<item 15>
Ware's Department Store
Ware’s Department Store is a historic building located in the city of New Rochelle in Westchester County, New York and is significant for both architectural and
commercial reasons.

 Ware's was Westchester’s first and, for many years, largest department store, and was prominently located on New Rochelle’s fashionable Main Street.

 The store operated from 1881 to the late 1930s, when the property was sold to the retailer Bloomingdale's to serve as their first suburban department store
location.

 Not only was Ware's a key place in New Rochelle during its 20th-century boom years, its founder and owner, Howard R. Ware was a leading figure in the rapidly
growing community as well.

 Ware first moved to New Rochelle from Massachusetts at the age of 13 and began to work as a clerk.

 In 1881 he became partner in the firm of Ware & Sheffield, which eventually became a stock company in 1913.

 renamed He was a director and vice president of the National City Bank of New Rochelle, a founder and first president of the local Y.M.C.A. from 1899 to 1916,
and an active member of St.
</item 15>

<item 16>
Great Neck School District
The Great Neck School District is a comprehensive community public school district primarily serving students in Great Neck, New York.

 It also serves students in some parts of Manhasset and New Hyde Park.

 It is Union Free School District Number 7 in the Town of North Hempstead, Nassau County, New York, United States, on Long Island.
</item 16>

<item 17>
Tabcorp Park Menangle
Tabcorp Park Menangle is a harness racing track in Sydney.

 Their main races are the Miracle Mile Pace, the NSW Derby, the NSW Oaks, the Len Smith Mile and the qualifiers for the Miracle Mile, the Allied Express Sprint
and the Canadian Club Sprint.

 It replaced Harold Park as Sydney's premier harness track in 2010.

 Fred Hastings and Anthony Manton are two callers that have called at the track before.
</item 17>

<item 18>
Christian Dior SE
Christian Dior SE (] ), commonly known as Dior, is a French luxury goods company controlled and chaired by French businessman Bernard Arnault, who also heads
LVMH – the world's largest luxury group.

 Dior itself holds 42.36% shares of and 59.01% voting rights within LVMH.
</item 18>

<item 19>
Fifth Avenue Transportation Company
The Fifth Avenue Transportation Company was a transportation company based in New York which was founded in 1885 and operated of horse-and-omninbus transit
along Fifth Avenue, with a route running from 89th Street to Bleecker Street using horse-drawn omnibuses.

 Fifth Avenue was unusual in that its residents opposed the installation of railway track for streetcars and was the only avenue in Manhattan to never see
streetcar service.

 The company was declared bankrupt of the earlier operator in 1896, and was succeeded by the Fifth Avenue Coach Company
</item 19>

<item 20>
Luxify
Luxify is a Hong Kong-based company, providing an online marketplace for new, vintage and pre-owned luxury goods.

 The company manages an online marketplace website in which members buy and sell a variety of luxury goods.

 It was Hong Kong's first online marketplace to buy and sell luxury goods The site has over 15 categories, including real estate, watches, jewelry, luxury cars,
yachts, aircraft, luxury handbags, art, collectibles, furniture, antiques and fine wines & spirits.

 As of March 2016, the website had over 22,000 listings from luxury dealers from all over the world, making a US$18.6 billion marketplace.

 Luxify also has offices in Singapore and London and local partners in Shanghai and Jakarta.
</item 20>
=== END ITEM id=3ad0b3fd29ca1e5e ===

=== ITEM id=3ac067d7684955c1 ===
Gold sentences and facts:
Sentence 0: Drawing is one of the major forms of expression within the visual arts . It is generally concerned with the marking of lines and areas of tone onto paper / other material , where the accurate representation of the visual world is expressed upon a plane surface . Traditional drawings were monochrome , or at least had little colour , while modern colored - pencil drawings may approach or cross a boundary between drawing and painting . In Western terminology , drawing is distinct from painting , even though similar media often are employed in both tasks . Dry media , normally associated with drawing , such as chalk , may be used in pastel paintings . Drawing may be done with a liquid medium , applied with brushes or pens . Similar supports likewise can serve both : painting generally involves the application of liquid paint onto prepared canvas or panels , but sometimes an underdrawing is drawn first on that same support .
  Fact 0.0: Drawing is one of the major forms of expression within the visual arts.
  Fact 0.1: Drawing is generally concerned with the marking of lines and areas of tone onto paper or other material.
  Fact 0.2: In drawing, the accurate representation of the visual world is expressed upon a plane surface.
  Fact 0.3: Traditional drawings were monochrome, or at least had little colour.
  Fact 0.4: Modern colored-pencil drawings may approach or cross a boundary between drawing and painting.
  Fact 0.5: In Western terminology, drawing is distinct from painting.
  Fact 0.6: Drawing and painting can employ similar media even though they are distinct tasks.
  Fact 0.7: Dry media normally associated with drawing, such as chalk, may be used in pastel paintings.
  Fact 0.8: Drawing may be done with a liquid medium applied with brushes or pens.
  Fact 0.9: Similar supports can serve both drawing and painting.
  Fact 0.10: Painting generally involves the application of liquid paint onto prepared canvas or panels.
  Fact 0.11: Sometimes an underdrawing is drawn first on the same support that is later painted.

Retrieved items:
<item 1>
Drawing ability involves perceiving the subject, making representational decisions, motor control, and judging one’s own drawing. Research links perception most
strongly to accuracy, inspiring Betty Edwards’s teaching approach and echoing John Ruskin’s emphasis on keen observation. Motor control matters during
mark-making but appears less influential. Visual memory, especially short-term memory as gaze shifts between subject and drawing, also supports accuracy.
Compared with non-artists, artists spend more time planning and evaluating possible strategies. Susan Dorothea White
</item 1>

<item 2>
Drawing is a visual art and a fundamental means of communication, made by marking paper or other surfaces with tools such as pencils, ink, charcoal, chalk,
pastels, and digital styluses. It ranges from monochrome sketches to colored work and is used in art, illustration, animation, architecture, engineering, and
science. Common forms include figure drawing, cartooning, and technical plans; methods include line work, stippling, shading, and tracing. Drawing predates
writing: prehistoric cave images
</item 2>

<item 3>
Drawing
Sometimes the artist leaves a section of the image untouched while filling in the remainder . The shape of the area to preserve can be painted with masking
fluid or cut out of a frisket and applied to the drawing surface , protecting the surface from stray marks until the mask is removed . Another method to
preserve a section of the image is to apply a spray - on fixative to the surface . This holds loose material more firmly to the sheet and prevents it from
smearing . However the fixative spray typically uses chemicals that can harm the respiratory system , so it should be employed in a well - ventilated area such
as outdoors . Another technique is subtractive drawing in which the drawing surface is covered with graphite or charcoal and then erased to make the image .
Tone ( edit ) A pencil drawing with hatching and shading Shading is the technique of varying the tonal values on the paper to represent the shade of the
material as well as the placement of the shadows . Careful attention to reflected light , shadows and highlights can result in a very realistic rendition of the
image . Blending uses an implement to soften or spread the original drawing strokes .
</item 3>

<item 4>
Drawing
Other tools used are circle compass , ruler , and set square . Fixative is used to prevent pencil and crayon marks from smudging . Drafting tape is used to
secure paper to drawing surface , and also to mask an area to keep it free of accidental marks , such as sprayed or spattered materials and washes . An easel or
slanted table is used to keep the drawing surface in a suitable position , which is generally more horizontal than the position used in painting . Technique (
edit ) Raphael , study for what became the Alba Madonna , with other sketches Antoine Watteau , trois crayons technique Almost all draftsmen use their hands and
fingers to apply the media , with the exception of some handicapped individuals who draw with their mouth or feet . Prior to working on an image , the artist
typically explores how various media work . They may try different drawing implements on practice sheets to determine value and texture , and how to apply the
implement to produce various effects . The artist 's choice of drawing strokes affects the appearance of the image . Pen and ink drawings often use hatching --
groups of parallel lines .
</item 4>

<item 5>
Drawing
World - renowned artists such as Pablo Picasso , Andy Warhol and Jean - Michel Basquiat helped challenge the status quo , with drawing being very much at the
centre of their practice , and often re-interpreting traditional technique . Basquiat 's drawings were produced in many different mediums , most commonly ink ,
pencil , felt - tip or marker , and oil - stick , and he drew on any surface that came to hand , such as doors , clothing , refrigerators , walls and baseball
helmets . Modern - day artists such as Tracey Emin observe the legacy and importance of drawing , engraving and print making techniques in their vast array ,
passed down through millennia .
</item 5>

<item 6>
The excerpt lists three references on drawing: John Ruskin’s *The Elements of Drawing* (1857); a 2010 study examining links between drawing ability, visual
memory, copying accuracy, and dyslexia; and a 2011 comparison of artists’ and nonartists’ thinking and evaluations while drawing.
</item 6>

<item 7>
Drawing
The wide availability of drawing instruments makes drawing one of the most common artistic activities . In addition to its more artistic forms , drawing is
frequently used in commercial illustration , animation , architecture , engineering and technical drawing . A quick , freehand drawing , usually not intended as
a finished work , is sometimes called a sketch . An artist who practices or works in technical drawing may be called a drafter , draftsman or a draughtsman .
Contents ( hide ) 1 Overview 2 History 2.1 Drawing in communication 2.2 Drawing in manuscripts 2.3 Drawing in science 2.4 Drawing as artistic expression 3
Notable artists and draftsmen 4 Materials 5 Technique 6 Tone 7 Form and proportion 8 Perspective 9 Artistry 10 Process 11 Seven Ps of drawing 12 See also 13
References 14 External links Overview ( edit ) Galileo Galilei . Phases of the Moon . 1616 . Drawing is one of the major forms of expression within the visual
arts . It is generally concerned with the marking of lines and areas of tone onto paper / other material , where the accurate representation of the visual world
is expressed upon a plane surface .
</item 7>

<item 8>
Drawing
Once these basic volumes have been assembled into a likeness , then the drawing can be refined into a more accurate and polished form . The lines of the
primitive volumes are removed and replaced by the final likeness . Drawing the underlying construction is a fundamental skill for representational art , and is
taught in many books and schools . Its correct application resolves most uncertainties about smaller details , and makes the final image look consistent . A
more refined art of figure drawing relies upon the artist possessing a deep understanding of anatomy and the human proportions . A trained artist is familiar
with the skeleton structure , joint location , muscle placement , tendon movement , and how the different parts work together during movement . This allows the
artist to render more natural poses that do not appear artificially stiff . The artist is also familiar with how the proportions vary depending on the age of
the subject , particularly when drawing a portrait . Two - point perspective drawing Perspective ( edit ) Linear perspective is a method of portraying objects
on a flat surface so that the dimensions shrink with distance . Each set of parallel , straight edges of any object , whether a building or a table , follows
lines that eventually converge at a vanishing point .
</item 8>

<item 9>
Drawing evolved from a preparatory tool into a sophisticated art form, especially during the Renaissance, when geometry and realistic representation gained
importance. Photography later reduced drawing’s status as a necessary representational skill. Drawing traditions reflected local culture and patronage: Dutch
works often stood alone as finished pieces, while Italian art reflected Church influence and French Classicism. Modernism encouraged abstraction. Artists
including Dürer, Picasso, Warhol, and Basquiat challenged conventions; Basquiat made over 1,500
</item 9>

<item 10>
Drawing
Traditional drawings were monochrome , or at least had little colour , while modern colored - pencil drawings may approach or cross a boundary between drawing
and painting . In Western terminology , drawing is distinct from painting , even though similar media often are employed in both tasks . Dry media , normally
associated with drawing , such as chalk , may be used in pastel paintings . Drawing may be done with a liquid medium , applied with brushes or pens . Similar
supports likewise can serve both : painting generally involves the application of liquid paint onto prepared canvas or panels , but sometimes an underdrawing is
drawn first on that same support . Drawing is often exploratory , with considerable emphasis on observation , problem - solving and composition . Drawing is
also regularly used in preparation for a painting , further obfuscating their distinction . Drawings created for these purposes are called studies Madame
Palmyre with Her Dog , 1897 . Henri de Toulouse - Lautrec There are several categories of drawing , including figure drawing , cartooning , doodling , and free
hand .
</item 10>

<item 11>
Drawing
These drawings , known as pictograms , depicted objects and abstract concepts . The sketches and paintings produced by Neolithic times were eventually stylised
and simplified in to symbol systems ( proto - writing ) and eventually into early writing systems . Drawing in manuscripts ( edit ) Before the widespread
availability of paper , 12th - century monks in European monasteries used intricate drawings to prepare illustrated , illuminated manuscripts on vellum and
parchment . Drawing has also been used extensively in the field of science , as a method of discovery , understanding and explanation . Drawing in science (
edit ) In 1616 , astronomer Galileo Galilei explained the changing phases of the moon through his observational telescopic drawings . In 1924 , geophysicist
Alfred Wegener used illustrations to visually demonstrate the origin of the continents . Drawing as artistic expression ( edit ) Drawing is used to express one
's creativity , and therefore has been prominent in the world of art . Throughout much of history , drawing was regarded as the foundation for artistic practice
. Initially , artists used and reused wooden tablets for the production of their drawings . Following the widespread availability of paper in the 14th century ,
the use of drawing in the arts increased .
</item 11>

<item 12>
Drawing
Drawing - wikipedia Drawing Jump to : navigation , search For other uses , see Drawing ( disambiguation ) . Pen and wash lion by Rembrandt in the Louvre Drawing
is a form of visual art in which a person uses various drawing instruments to mark paper or another two - dimensional medium . Instruments include graphite
pencils , pen and ink , inked brushes , wax colored pencils , crayons , charcoal , chalk , pastels , various kinds of erasers , markers , styluses , various
metals ( such as silverpoint ) and electronic drawing . A drawing instrument releases a small amount of material onto a surface , leaving a visible mark . The
most common support for drawing is paper , although other materials , such as cardboard , plastic , leather , canvas , and board , may be used . Temporary
drawings may be made on a blackboard or whiteboard or indeed almost anything . The medium has been a popular and fundamental means of public expression
throughout human history . It is one of the simplest and most efficient means of communicating visual ideas . The wide availability of drawing instruments makes
drawing one of the most common artistic activities .
</item 12>

<item 13>
Drawing
Pen and ink drawings often use hatching -- groups of parallel lines . Cross-hatching uses hatching in two or more different directions to create a darker tone .
Broken hatching , or lines with intermittent breaks , form lighter tones -- and controlling the density of the breaks achieves a gradation of tone . Stippling
uses dots to produce tone , texture and shade . Different textures can be achieved depending on the method used to build tone . Drawings in dry media often use
similar techniques , though pencils and drawing sticks can achieve continuous variations in tone . Typically a drawing is filled in based on which hand the
artist favors . A right - handed artist draws from left to right to avoid smearing the image . Erasers can remove unwanted lines , lighten tones , and clean up
stray marks . In a sketch or outline drawing , lines drawn often follow the contour of the subject , creating depth by looking like shadows cast from a light in
the artist 's position . Sometimes the artist leaves a section of the image untouched while filling in the remainder .
</item 13>

<item 14>
Drawing uses atmospheric haze to emphasize foreground objects. Artistic composition arranges elements to communicate ideas and create visual harmony; lighting
and shadow shape mood and appearance, while artists consider both the figure and surrounding negative space. Background objects must be positioned convincingly.
Preparatory studies test details and techniques, though they may become artworks themselves. Drawing skill varies, and visual accuracy means depicting a
recognizable object in its specific setting without adding unseen or omitting visible details.
</item 14>

<item 15>
Drawing
At this point , drawing was commonly used as a tool for thought and investigation , acting as a study medium whilst artists were preparing for their final
pieces of work . The Renaissance brought about a great sophistication in drawing techniques , enabling artists to represent things more realistically than
before , and revealing an interest in geometry and philosophy . The invention of the first widely available form of photography led to a shift in the hierarchy
of the arts . Photography offered an alternative to drawing as a method for accurately representing visual phenomena , and traditional drawing practice was
given less emphasis as an essential skill for artists , particularly so in Western society . Example of a typical drawing by American artist and notable
draftsman , Jean - Michel Basquiat , Untitled ( Axe / Rene ) 1982 . Basquiat produced over 1500 drawings and pushed the boundaries of drawing in the late 20th -
century Notable artists and draftsmen ( edit ) Drawing became significant as an art form around the late 15th century , with artists and master engravers such
as Albrecht Dürer and Martin Schongauer ( c. 1448 - 1491 ) , the very first Northern engraver known by name .
</item 15>

<item 16>
Artists first build a likeness from basic volumes, then remove construction lines and refine it. Sound underlying construction resolves detail uncertainties and
creates consistency. Natural figure drawing requires knowledge of skeletons, joints, muscles, tendons, movement, and age-related proportions. Linear perspective
depicts distance by making dimensions shrink; parallel straight edges converge at vanishing points.
</item 16>

<item 17>
Drawing tools include compasses, rulers, set squares, fixative to prevent smudging, drafting tape to secure paper or mask areas, and easels or slanted tables
that position the surface more horizontally than for painting. Artists typically test media and implements on practice sheets to explore value, texture, and
effects. Most draw by hand; some disabled artists use their mouths or feet. Stroke choice shapes an image’s appearance; pen-and-ink artists often use
hatching—groups of parallel lines.
</item 17>

<item 18>
Drawing
Escher Arshile Gorky George Grosz Paul Klee Oscar Kokoschka Käthe Kollwitz Alfred Kubin André Masson Alphonse Mucha Jules Pascin Pablo Picasso Egon Schiele Jean
- Michel Basquiat Andy Warhol Frank Auerbach 21st : Tracey Emin Banksy Materials ( edit ) The medium is the means by which ink , pigment or color are delivered
onto the drawing surface . Most drawing media are either dry ( e.g. graphite , charcoal , pastels , Conté , silverpoint ) , or use a fluid solvent or carrier (
marker , pen and ink ) . Watercolor pencils can be used dry like ordinary pencils , then moistened with a wet brush to get various painterly effects . Very
rarely , artists have drawn with ( usually decoded ) invisible ink . Metalpoint drawing usually employs either of two metals : silver or lead . More rarely used
are gold , platinum , copper , brass , bronze , and tinpoint . Paper comes in a variety of different sizes and qualities , ranging from newspaper grade up to
high quality and relatively expensive paper sold as individual sheets .
</item 18>

<item 19>
The excerpt lists references about drawing and drawing accuracy: van Somers (1989) on drawing-related neuropsychology; Cohen and Jones (2008) on shape constancy
and drawing accuracy; Betty Edwards’s *Drawing on the Right Side of the Brain* (1989); and John Ruskin’s *The Elements of Drawing* (1857).
</item 19>

<item 20>
Drawing
There are also many drawing methods , such as line drawing , stippling , shading , the surrealist method of entopic graphomania ( in which dots are made at the
sites of impurities in a blank sheet of paper , and lines are then made between the dots ) , and tracing ( drawing on a translucent paper , such as tracing
paper , around the outline of preexisting shapes that show through the paper ) . A quick , unrefined drawing may be called a sketch . In fields outside art ,
technical drawings or plans of buildings , machinery , circuitry and other things are often called `` drawings '' even when they have been transferred to
another medium by printing . History ( edit ) Drawing in communication ( edit ) Drawing is one of the oldest forms of human expression , with evidence for its
existence preceding that of written communication . It is believed that drawing was used as a specialised form of communication before the invention of the
written language , demonstrated by the production of cave and rock paintings around 30,000 years ago ( Art of the Upper Paleolithic ) . These drawings , known
as pictograms , depicted objects and abstract concepts .
</item 20>
=== END ITEM id=3ac067d7684955c1 ===
