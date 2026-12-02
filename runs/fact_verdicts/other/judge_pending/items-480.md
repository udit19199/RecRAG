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

=== ITEM id=a0a2d824f2a28105 ===
Gold sentences and facts:
Sentence 0: Wheelock Whitney may refer to one of three members of the Whitney family:
  Fact 0.0: Wheelock Whitney may refer to one of three members of the Whitney family.
Sentence 1: The Whitney family is an American family notable for their social prominence, wealth, business enterprises and philanthropy, founded by John Whitney (1592–1673) who came from London, England to Watertown, Massachusetts in 1635.
  Fact 1.0: The Whitney family is an American family.
  Fact 1.1: The Whitney family is notable for their social prominence, wealth, business enterprises and philanthropy.
  Fact 1.2: The Whitney family was founded by John Whitney (1592–1673).
  Fact 1.3: John Whitney came from London, England.
  Fact 1.4: John Whitney came to Watertown, Massachusetts.
  Fact 1.5: John Whitney came to Watertown, Massachusetts in 1635.

Retrieved items:
<item 1>
John G. Wilson
John Guy Wilson (1842–1892) was a Manchester, UK patent agent and the founder of Wilson Gunn, one of the oldest firms of Patent and Trade Mark Attorneys in the
UK.

 John G. Wilson built up the business until his death in the 1890s.

 As a side line he acted as agent to the Alliance Insurance Company.

 There is no record that Mr. Wilson ever became a member of the Chartered Institute of Patent Agents.
</item 1>

<item 2>
Rockefeller family
The Rockefeller family ( ) is an American industrial, political, and banking family that made one of the world's largest fortunes in the oil business during the
late 19th and early 20th centuries, with John D. Rockefeller and his brother William Rockefeller primarily through Standard Oil.

 The family is also known for its long association with and control of Chase Manhattan Bank.

 They are considered to be one of the most powerful families, if not the most powerful family, in the history of the United States.
</item 2>

<item 3>
Manhasset Stable
The Manhasset Stable was the "nom de course" for an American Thoroughbred horse racing stable established in the early 1930s by Joan Whitney Payson, founder of
the New York Mets baseball team and a member of the prominent New York City Whitney family who have been major figures in the sport for more than one hundred
years.

 Joan Payson named the stable for Manhasset, New York where she grew up.
</item 3>

<item 4>
Wickliffe Draper
Wickliffe Draper (August 9, 1891 – 1972) was an American multimillionaire and philanthropist.

 He was an ardent eugenicist and lifelong advocate of strict racial segregation.

 In 1937, he founded the Pioneer Fund, a registered charitable organisation established to provide scholarships for descendants of original white American
settlers and to support research into heredity and eugenics; he later became its principal benefactor.
</item 4>

<item 5>
Roscoe Channing
Roscoe H. Channing, Jr. (January 7, 1868 – April 1, 1961) was an All-American football player, member of the Rough Riders and mining executive.

 Channing was an All-American halfback for Princeton University.

 He was one of eleven players selected by Caspar Whitney for the first ever College Football All-America Team in 1889.

 When the Spanish–American War commenced in 1898, Channing enlisted in Theodore Roosevelt's Rough Riders.

 Roosevelt took pride in how many Ivy League football players enlisted in the Rough Riders.

 Channing later went into the mining business and managed the mining operations of the Whitney family.

 In the 1920s, he formed a partnership with his friend Cornelius Vanderbilt Whitney.

 The two formed the Hudson Bay Mining and Smelting Company in Flin Flon, Saskatchewan, Canada, and Channing served as the company's President.

 Channing died in 1961.
</item 5>

<item 6>
Gertrude Vanderbilt Whitney
Gertrude Vanderbilt Whitney (January 9, 1875 – April 18, 1942) was an American sculptor, art patron and collector, and founder in 1931 of the Whitney Museum of
American Art in New York City.

 She was a prominent social figure and hostess, who was born into the wealthy Vanderbilt family and married into the Whitney family.
</item 6>

<item 7>
Ross Winans
Ross Winans (1796–1877) was an American inventor, mechanic, and builder of locomotives and railroad machinery.

 He is also noted for design of pioneering cigar-hulled ships.

 Winans, one of the United States' first multi-millionaires, was involved in national and state politics, a southern-sympathizer and was a vehement "states'
rights" advocate.

 His outspoken anti-federal stance as a member of the Maryland House of Delegates, the lower chamber of the General Assembly, (state legislature) led to his
temporary arrest on board a Baltimore and Ohio Railroad train returning from an early session of the legislature held in the western Maryland town of Frederick
to avoid the Union Army-occupied state capital of Annapolis in April–May, 1861, to consider the possibilities of state secession, during the early decisive
period of the American Civil War.

 Winans was related to James McNeill Whistler through marriage (Whistler's brother George married Winans' daughter Julia).
</item 7>

<item 8>
James Scollay Whitney
James Scollay Whitney (May 19, 1811 – October 24, 1878) was an American business executive and politician.

 He was the father of Henry Melville Whitney and William Collins Whitney, founders of the Whitney family business interests.
</item 8>

<item 9>
Greentree Stable
Greentree Stable, in Red Bank, New Jersey, was a major American thoroughbred horse racing stable and breeding farm established in 1914 by Payne Whitney of the
Whitney family of New York City.

 Payne Whitney operated a horse farm and stable at Saratoga Springs, New York with his brother Harry Payne Whitney, who also had a large stable of horses.

 Greentree Stable had a training base at Aiken, South Carolina, while Greentree Farm in Lexington, Kentucky was established in 1925 as its breeding arm.
</item 9>

<item 10>
John D. Rockefeller III
John Davison Rockefeller III (March 21, 1906 – July 10, 1978) was a philanthropist and third-generation member of the prominent Rockefeller family.

 He was the eldest son of philanthropists John D. Rockefeller Jr. and Abby Aldrich Rockefeller.

 His siblings were Abby, Nelson, Laurance, Winthrop, and David.
</item 10>

<item 11>
Biddle family
The American Biddle family of Philadelphia began when William Biddle (1630–1712) and Sarah Kempe (1634–1709), Quakers, emigrated from England to America in
1681, in part, to avoid religious persecution.

 Having acquired extensive rights to over 43000 acre of lands in Quaker West Jersey, they settled first at Burlington.

 Two third generation brothers, William Biddle, 3rd (1698–1756), and John Biddle (1707–1789), moved from Mount Hope (1684) near Bordentown to Philadelphia in
the 1720s and 1730s and constituted the first generation of the Philadelphia Biddle family.
</item 11>

<item 12>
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
</item 12>

<item 13>
John Hay Whitney
John Hay Whitney (August 17, 1904 – February 8, 1982), colloquially known as Jock Whitney, was U.S. Ambassador to the United Kingdom, publisher of the "New York
Herald Tribune", and president of the Museum of Modern Art.

 He was a member of the Whitney family.
</item 13>

<item 14>
David Rockefeller
David Rockefeller (June 12, 1915 – March 20, 2017) was an American banker who was chairman and chief executive of Chase Manhattan Corporation.

 He was the oldest living member of the Rockefeller family and family patriarch from August 2004 until his death in March 2017.

 Rockefeller was a son of John D. Rockefeller Jr. and Abby Aldrich Rockefeller, and a grandson of John D. Rockefeller and Laura Spelman Rockefeller.
</item 14>

<item 15>
Harry Payne Whitney
Harry Payne Whitney (April 29, 1872 – October 26, 1930) was an American businessman, thoroughbred horse breeder, and member of the prominent Whitney family.
</item 15>

<item 16>
Rockefeller Brothers Fund
The Rockefeller Brothers Fund (RBF) is a philanthropic foundation created and run by members of the Rockefeller family.

 It was founded in New York City in 1940 as the primary philanthropic vehicle for the five third-generation Rockefeller brothers: John D. Rockefeller III,
Nelson, Laurance, Winthrop and David.

 It is distinct from the Rockefeller Foundation.

 The Rockefellers are an industrial, political, and banking family that made one of the world's largest fortunes in the oil business during the late 19th and
early 20th centuries.
</item 16>

<item 17>
Whitney family
The Whitney family is an American family notable for their social prominence, wealth, business enterprises and philanthropy, founded by John Whitney (1592–1673)
who came from London, England to Watertown, Massachusetts in 1635.

 The historic family mansion in Watertown, known as The Elms, was built in 1710.
</item 17>

<item 18>
Charles Andrew Whitney
Charles Andrew Whitney (November 14, 1864- December 31, 1912) was an American businessman and industrialist in the late 19th century, born in Princeton,
Massachusetts.

 He was part of the prominent American Whitney family.

 In 1859, Charles, his brother Levi L. Whitney, and Orville E. Thompson helped lead the large-scale manufacturing of leather boots and shoes in Chicago and were
attributed with successfully running the first factory of its kind there.

 Whitney himself held patents for the manufacture of leather.
</item 18>

<item 19>
William Pynchon
William Pynchon (October 11, 1590 – October 29, 1662) was an English colonist and fur trader in North America best known as the founder of Springfield,
Massachusetts, USA.

 He was also a colonial treasurer, original patentee of the Massachusetts Bay Colony, and the iconoclastic author of the New World's first banned book.

 An original settler of Roxbury, Massachusetts, Pynchon became dissatisfied with that town's notoriously rocky soil and in 1635, led the initial settlement
expedition to Springfield, Hampden County, Massachusetts, where he found exceptionally fertile soil and a fine spot for conducting trade.

 In 1636, he returned to officially purchase its land, then known as "Agawam."

 In 1640, Springfield was officially renamed after Pynchon's home village, now a suburb of Chelmsford in Essex, England — due to Pynchon's grace following a
dispute with Hartford, Connecticut's Captain John Mason over, essentially, whether to treat local natives as friends or enemies.

 (Pynchon was a man of peace and also very business-minded — thus he advocated for friendship with the region's natives.)
</item 19>

<item 20>
Wheelock Whitney
Wheelock Whitney may refer to one of three members of the Whitney family:
</item 20>
=== END ITEM id=a0a2d824f2a28105 ===

=== ITEM id=3727375b8e665e23 ===
Gold sentences and facts:
Sentence 0: Roger Federer was the defending champion and successfully defended his title , defeating Marin Čilić in the final , 6 -- 2 , 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 . It was Federer 's 20th Grand Slam singles title and record - equalling sixth Australian Open men 's singles title ( tied with Roy Emerson and Novak Djokovic ) . With the win , Federer became the first male player to win at least six titles at two Grand Slam tournaments ( six at the Australian Open and eight at Wimbledon ) . Federer became the oldest man to win a Grand Slam singles title in the Open era since Ken Rosewall in 1972 . The time span between Federer 's first Grand slam glory at Wimbledon and this latest , almost 15 years , is an Open era record in the men 's singles field . This was also the 10th time that Federer has defended a Grand Slam title , with the previous time being at the 2008 US Open . Čilić became the first Croatian player to reach a singles final at the Australian Open .
  Fact 0.0: Roger Federer was the defending champion.
  Fact 0.1: Roger Federer successfully defended his title.
  Fact 0.2: Roger Federer defeated Marin Čilić in the final.
  Fact 0.3: The final score was 6-2, 6-7, 6-3, 3-6, 6-1.
  Fact 0.4: The win was Roger Federer's 20th Grand Slam singles title.
  Fact 0.5: The win was Roger Federer's record-equalling sixth Australian Open men's singles title.
  Fact 0.6: Roger Federer's sixth Australian Open men's singles title tied him with Roy Emerson and Novak Djokovic.
  Fact 0.7: With the win, Roger Federer became the first male player to win at least six titles at two Grand Slam tournaments.
  Fact 0.8: Roger Federer won six of those titles at the Australian Open.
  Fact 0.9: Roger Federer won eight of those titles at Wimbledon.
  Fact 0.10: Roger Federer became the oldest man to win a Grand Slam singles title in the Open era since Ken Rosewall won one in 1972.
  Fact 0.11: The time span between Roger Federer's first Grand Slam title at Wimbledon and his latest Grand Slam title is almost 15 years.
  Fact 0.12: That time span is an Open era record in men's singles.
  Fact 0.13: This was Roger Federer's 10th defense of a Grand Slam title.
  Fact 0.14: Roger Federer's previous Grand Slam title defense was at the 2008 US Open.
  Fact 0.15: Marin Čilić became the first Croatian player to reach a singles final at the Australian Open.
Sentence 1: Men 's Singles 2018 Australian Open Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2 , 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 Details Draw 128 ( 16 Q / 8 WC ) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 Australian Open 2019 →
  Fact 1.0: The men's singles champion of the 2018 Australian Open was Roger Federer.
  Fact 1.1: The men's singles runner-up of the 2018 Australian Open was Marin Čilić.
  Fact 1.2: The 2018 Australian Open men's singles final score was 6-2, 6-7, 6-3, 3-6, 6-1.
  Fact 1.3: The 2018 Australian Open men's singles draw had 128 entries (16 qualifiers and 8 wild cards).
  Fact 1.4: The 2018 Australian Open men's singles had 32 seeds.
  Fact 1.5: The previous edition was the 2017 Australian Open.
  Fact 1.6: The next edition was the 2019 Australian Open.

Retrieved items:
<item 1>
2018 Australian Open – Men's Singles
29 January 2018 . Retrieved 7 February 2018 . Jump up ^ `` Roger Federer beats Marin Cilic to win Australian Open 2018 men 's singles final -- as it happened ''
. Guardian . 28 January 2018 . Retrieved 7 February 2018 . Jump up ^ `` From Milan To Melbourne , Chung Keeps Surging '' . atpworldtour.com. 24 January 2018 .
Retrieved 24 January 2018 . Jump up ^ Ryan , Peter ( 2018 - 01 - 23 ) . `` Hyeon Chung takes South Korean tennis to the world '' . The Sydney Morning Herald .
Retrieved 2018 - 01 - 24 . Jump up ^ `` Five takeaways from Hyeon Chung 's Aussie Open win over Novak Djokovic '' . Tennis.com. 22 January 2018 . Retrieved 23
January 2018 . Australian Open ( Open Era ) singles drawsheets Men 's singles 1969 1970 1971 1972 1973 1976 1977 Jan
</item 1>

<item 2>
2018 Australian Open – Men's Singles
1965 1966 1967 1968 Open era 1969 1970 1971 1972 1973 1976 1977 1977 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998
1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Australian Open men 's singles champions ( 1969 ) Rod Laver ( 1970 )
Arthur Ashe ( 1971 ) Ken Rosewall ( 1972 ) Ken Rosewall ( 1973 ) John Newcombe ( 1974 ) Jimmy Connors ( 1975 ) John Newcombe ( 1976 ) Mark Edmondson ( 1977 (
Jan ) ) Roscoe Tanner ( 1977 ( Dec ) ) Vitas Gerulaitis (
</item 2>

<item 3>
2018 Australian Open – Men's Singles
1970 1971 1972 1973 1976 1977 Jan Dec 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005
2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Women 's singles 1969 1970 1971 1972 1973 1976 1977 Jan Dec 1978 1979 1980 1981 1982 1984 1985 1986
1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012
</item 3>

<item 4>
2018 Australian Open – Men's Singles
) ) Roscoe Tanner ( 1977 ( Dec ) ) Vitas Gerulaitis ( 1978 ) Guillermo Vilas ( 1979 ) Guillermo Vilas ( 1980 ) Brian Teacher ( 1981 ) Johan Kriek ( 1982 ) Johan
Kriek ( 1983 ) Mats Wilander ( 1984 ) Mats Wilander ( 1985 ) Stefan Edberg ( 1986 ) Not Held ( 1987 ) Stefan Edberg ( 1988 ) Mats Wilander ( 1989 ) Ivan Lendl (
1990 ) Ivan Lendl ( 1991 ) Boris Becker ( 1992 ) Jim Courier ( 1993 ) Jim Courier ( 1994 ) Pete Sampras ( 1995 ) Andre Agassi ( 1996 ) Boris Becker ( 1997 )
Pete Sampras ( 1998 ) Petr Korda ( 1999 ) Yevgeny Kafelnikov ( 2000 ) Andre Agassi ( 2001 ) Andre Agassi ( 2002 ) Thomas Johansson ( 2003 ) Andre Agassi ( 2004
) Roger Federer ( 2005 )
</item 4>

<item 5>
2018 Australian Open – Men's Singles
2003 ) Andre Agassi ( 2004 ) Roger Federer ( 2005 ) Marat Safin ( 2006 ) Roger Federer ( 2007 ) Roger Federer ( 2008 ) Novak Djokovic ( 2009 ) Rafael Nadal (
2010 ) Roger Federer ( 2011 ) Novak Djokovic ( 2012 ) Novak Djokovic ( 2013 ) Novak Djokovic ( 2014 ) Stanislas Wawrinka ( 2015 ) Novak Djokovic ( 2016 ) Novak
Djokovic ( 2017 ) Roger Federer ( 2018 ) Roger Federer 2018 ATP World Tour `` 2017 2019 '' Grand Slam events Australian Open ( S , D , X ) French Open ( S , D ,
X ) Wimbledon ( S , D , X ) US Open ( S , D , X ) ATP World Tour Masters 1000 Indian Wells ( S , D ) Miami ( S , D ) Monte Carlo ( S , D ) Madrid ( S , D ) Rome
( S , D ) Montreal ( S , D ) Cincinnati ( S ,
</item 5>

<item 6>
2018 Australian Open – Men's Singles
2 Section 6 4.4. 3 Section 7 4.4. 4 Section 8 5 References Seeds ( edit ) 01 . Rafael Nadal ( Quarterfinals , retired ) 02 . Roger Federer ( Champion ) 03 .
Grigor Dimitrov ( Quarterfinals ) 04 . Alexander Zverev ( Third round ) 05 . Dominic Thiem ( Fourth round ) 06 . Marin Čilić ( Final ) 07 . David Goffin (
Second round ) 08 . Jack Sock ( First round ) 09 . Stan Wawrinka ( Second round ) 10 . Pablo Carreño Busta ( Fourth round ) 11 . Kevin Anderson ( First round )
12 . Juan Martín del Potro ( Third round ) 13 . Sam Querrey ( Second round ) 14 . Novak Djokovic ( Fourth round ) 15 . Jo - Wilfried Tsonga ( Third round ) 16 .
John Isner ( First round ) 17 .
</item 6>

<item 7>
2018 Australian Open – Men's Singles
Nadal retained the top ranking by reaching the quarterfinals . This was the first time since the 2008 Wimbledon Championships that two unseeded players ( Chung
Hyeon and Kyle Edmund ) reached the semifinals of the men 's singles event at a Grand Slam tournament , and the first time at the Australian Open since 1999 .
Chung became the first South Korean player to reach the quarterfinals and semifinals of a Grand Slam event . Djokovic 's fourth - round loss to Chung was his
first straight - sets loss at the Australian Open since 2007 . Contents ( hide ) 1 Seeds 2 Qualifying 3 Wildcards 4 Draw 4.1 Key 4.2 Finals 4.3 Top half 4.3. 1
Section 1 4.3. 2 Section 2 4.3. 3 Section 3 4.3. 4 Section 4 4.4 Bottom half 4.4. 1 Section 5 4.4. 2 Section 6 4.4. 3 Section 7 4.4.
</item 7>

<item 8>
2018 Australian Open – Men's Singles
2018 Australian Open -- men 's singles - wikipedia 2018 Australian Open -- men 's singles Jump to : navigation , search Men 's Singles 2018 Australian Open
Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2 , 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 Details Draw 128 ( 16 Q / 8 WC ) Seeds 32 Events Singles
men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 Australian Open 2019
→ Main article : 2018 Australian Open Roger Federer was the defending champion and successfully defended his title , defeating Marin Čilić in the final , 6 -- 2
, 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 . It was Federer 's 20th Grand Slam singles title and record - equalling sixth Australian Open men 's singles title ( tied
with Roy Emerson and Novak Djokovic ) .
</item 8>

<item 9>
2018 Australian Open – Men's Singles
With the win , Federer became the first male player to win at least six titles at two Grand Slam tournaments ( six at the Australian Open and eight at Wimbledon
) . Federer became the oldest man to win a Grand Slam singles title in the Open era since Ken Rosewall in 1972 . The time span between Federer 's first Grand
slam glory at Wimbledon and this latest , almost 15 years , is an Open era record in the men 's singles field . This was also the 10th time that Federer has
defended a Grand Slam title , with the previous time being at the 2008 US Open . Čilić became the first Croatian player to reach a singles final at the
Australian Open . Federer and Rafael Nadal were in contention for the ATP no . 1 singles ranking at the start of the tournament . Nadal retained the top ranking
by reaching the quarterfinals .
</item 9>

<item 10>
2018 Australian Open – Men's Singles
2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Australian Open men 's singles drawsheets Pre-Open era 1905 1906 1907 1908 1909 1910 1911 1912 1913
1914 1915 1916 -- 1918 ( WWI ) 1919 1920 1921 1922 1923 1924 1925 1926 1927 1928 1929 1930 1931 1932 1933 1934 1935 1936 1937 1938 1939 1940 1941 -- 1945 ( WWII
) 1946 1947 1948 1949 1950 1951 1952 1953 1954 1955 1956 1957 1958 1959 1960 1961 1962 1963 1964 1965 1966 1967 1968 Open era 1969 1970
</item 10>
=== END ITEM id=3727375b8e665e23 ===

=== ITEM id=3724f3c4928bf96d ===
Gold sentences and facts:
Sentence 0: Suzanne N.J. 'Susie' Chun Oakland is a Democratic member of the Hawaii Senate, representing the 13th District since 1996.
  Fact 0.0: Suzanne N.J. 'Susie' Chun Oakland is a Democratic member of the Hawaii Senate.
  Fact 0.1: Suzanne N.J. 'Susie' Chun Oakland represents the 13th District.
  Fact 0.2: Suzanne N.J. 'Susie' Chun Oakland has represented the 13th District since 1996.
Sentence 1:  Previously she was a member of the Hawaii House of Representatives from 1990-96.
  Fact 1.0: Suzanne N.J. 'Susie' Chun Oakland was previously a member of the Hawaii House of Representatives.
  Fact 1.1: Suzanne N.J. 'Susie' Chun Oakland was a member of the Hawaii House of Representatives from 1990 to 1996.
Sentence 2:  The lower chamber of the legislature is the Hawaiʻi House of Representatives.
  Fact 2.0: The lower chamber of the Hawaii legislature is the Hawaiʻi House of Representatives.

Retrieved items:
<item 1>
Ophelia Ford
Ophelia Ford (born July 5, 1950) was a member of the Tennessee Senate.

 She is the younger sister of former state senator John Ford and former Congressman Harold Ford, Sr., and the aunt of former Congressman Harold Ford, Jr. She
represented Senate District 29, which covers South Memphis and North Memphis.
</item 1>

<item 2>
Duncan v. Kahanamoku
Duncan v. Kahanamoku, 327 U.S. 304 (1946), was a decision by the United States Supreme Court.

 It is often associated with the Japanese exclusion cases ("Hirabayashi v. United States", "Korematsu v. United States" and "Ex parte Endo") because it involved
wartime curtailment of fundamental civil liberties under the aegis of military authority, though in this case neither the plaintiff nor the nominal defendant
were Japanese.
</item 2>

<item 3>
Oregon Territorial Legislature
Oregon’s Territorial Legislature was a bicameral legislative body created by the United States Congress in 1848 as the legislative branch of the government of
the Oregon Territory.

 The upper chamber Council and lower chamber House of Representatives first met in July 1849; they served as the region's legislative body until Oregon became a
state in February 1859, when they were replaced by the bicameral Oregon State Legislature.
</item 3>

<item 4>
Haleiwa, Hawaii
Haleʻ iwa is a North Shore community and census-designated place (CDP) in the Waialua District of the island of Oʻ ahu, City and County of Honolulu.
</item 4>

<item 5>
Hajime Hirota
Hajime Hirota (広田 一 , Hirota Hajime , born October 10, 1968) is a Japanese politician of the Democratic Party and a former member of the House of Councillors in
the National Diet, having served two terms from 2004 until 2016.

 He previously served two terms in the Kōchi Prefectural Assembly from 1995 until 2001.
</item 5>

<item 6>
Maryland General Assembly
The Maryland General Assembly is the state legislature of the U.S. state of Maryland that convenes within the State House in Annapolis.

 It is a bicameral body: the upper chamber, the Maryland State Senate, has 47 representatives and the lower chamber, the Maryland House of Delegates, has 141
representatives.

 Members of both houses serve four-year terms.

 Each house elects its own officers, judges the qualifications and election of its own members, establishes rules for the conduct of its business, and may
punish or expel its own members.
</item 6>

<item 7>
Charles Hastings Judd
Colonel Charles Hastings Judd (September 8, 1835 – April 18, 1890) was an American businessman, rancher, courtier and politician of the Kingdom of Hawaii.

 He served as Chamberlain and Colonel of the military staff of King Kalākaua and traveled with the monarch on his 1881 world tour.
</item 7>

<item 8>
2009 Hansol Korea Open – Doubles
Chuang Chia-jung and Hsieh Su-wei were the defending champion, but Hsieh chose not to participate that year.

 Chuang partnered with Yan Zi, but they lost in the semifinals against Chan Yung-jan and Abigail Spears.

Chan Yung-jan and Abigail Spears won in the final 6–3, 6–4 against Carly Gullickson and Nicole Kriz.
</item 8>

<item 9>
Cherushii
Cherushii (Chelsea Faith Dolan) (September 14, 1983 – December 2, 2016) was an American electronic music producer, DJ, live performer, and radio host based in
San Francisco.

 Influenced by house music, Detroit techno, and disco, she released several recordings on the independent dance music label 100% Silk, including "Queen of
Cups", "Far Away So Close", and "Memory of Water", reissued in 2017.

 KQED named Cherushii's album "Meow Wolf’s Arcade Soundtracks: Wiggy’s Plasma Plex" one of the 10 best bay area albums of 2016.

 While Cherushii has received little recognition from mainstream media, her music is of enormous influence in the underground music scene.

 Fellow electronic musician Maria Minerva has called Cherushii criminally underrated.
</item 9>

<item 10>
Suzanne Chun Oakland
Suzanne N.J. 'Susie' Chun Oakland is a Democratic member of the Hawaii Senate, representing the 13th District since 1996.

 Previously she was a member of the Hawaii House of Representatives from 1990-96.

 She is generally considered to have liberal political views.
</item 10>

<item 11>
Lillian Hellman
Lillian Florence Hellman (June 20, 1905 – June 30, 1984) was an American dramatist and screenwriter known for her success as a playwright on Broadway, as well
as her left-wing sympathies and political activism.

 She was blacklisted after her appearance before the House Committee on Un-American Activities (HUAC) at the height of the anti-communist campaigns of 1947–52.

 Although she continued to work on Broadway in the 1950s, her blacklisting by the American film industry caused a drop in her income.

 Many praised Hellman for refusing to answer questions by HUAC, but others believed, despite her denial, that she had belonged to the Communist Party.
</item 11>

<item 12>
Hawaii State Legislature
The Hawaii State Legislature is the state legislature of the U.S. state of Hawaii.

 The state legislature is a bicameral body consisting of a lower house, the Hawaii State House of Representatives, with 51 representatives, and an upper house,
the 25-member Hawaii State Senate.

 There are a total of 76 representatives in the legislature, each representing single member districts across the islands.

 The powers of the legislature are granted under Article III of the Constitution of Hawaii.
</item 12>

<item 13>
John Márquez
John E. Márquez is an American Democratic politician and activist who has held various positions in Richmond, California city government over a span
twenty-three years in addition to further years of service before and after in the West County Area.

 This includes eighteen years as a city councilman and a stint as vice mayor.

 He was the first Latino to serve on the Richmond City Council.

 Originally he was an appointee to the council in 1985 and won an election to that seat in 1987, he subsequently lost his second bid in 1991.

 However he was elected again in 1993 and twice more in 1997 and 2004.

 In 1990 and 1998 he also served as vice mayor.

 Márquez was defeated for re-election in 2008, and also lost a mayoral bid in 2001 to Green Gayle McLaughlin.

 In addition to his elected offices in the city of Richmond, he has held various other positions in Contra Costa County, California on various commissions
including college trustee.
</item 13>

<item 14>
2012 Hawaii Warriors football team
The 2012 Hawaii Warriors football team represented the University of Hawaii at Manoa in the 2012 NCAA Division I FBS football season.

 They were led by first-year head coach Norm Chow and played their home games at Aloha Stadium.

 They were first year members of the Mountain West Conference.

 They finished the season 3–9, 1–7 in Mountain West play to finish in a tie for ninth place.
</item 14>

<item 15>
Hawaii Senate
The Hawaiʻi State Senate is the upper chamber of the Hawaii State Legislature.

 The senate consists of twenty-five members elected from an equal number of constituent districts across the islands.

 The senate is led by the President of the Senate, elected from the membership of the body, currently Ron Kouchi.

 The forerunner of the Hawaii State Senate during the government of the Kingdom of Hawaiʻ i was the House of Nobles originated in 1840.

 In 1894 the Constitution of the Republic of Hawaii renamed the upper house the present senate.

 Senators are elected to four-year terms and are not subject to term limits.

 Like most state legislatures in the United States, the Hawaii State Senate is a part-time body and senators often have active careers outside government.

 The lower chamber of the legislature is the Hawaiʻi House of Representatives.

 The membership of the Senate also elects additional officers to include the Senate Vice President, Senate Chief Clerk, Assistant Chief Clerk, Senate Sergeant
at Arms and Assistant Sergeant at Arms.
</item 15>

<item 16>
Hawaii State Capitol
The Hawaii State Capitol is the official statehouse or capitol building of the U.S. state of Hawaii.

 From its chambers, the executive and legislative branches perform the duties involved in governing the state.

 The Hawaii State Legislature—composed of the twenty-five member Hawaii State Senate led by the President of the Senate and the fifty-one member Hawaii State
House of Representatives led by the Speaker of the House—convenes in the building.

 Its principal tenants are the Governor of Hawaii and Lieutenant Governor of Hawaii, as well as all legislative offices and the Legislative Reference Bureau.
</item 16>

<item 17>
Monica Lynn
Monica Lynn is an American composer who lives and works in the San Francisco Bay area.

 She graduated with a Bachelor of Music degree from the University of Texas at Austin, where she studied with Stefan Kostka, David Neumeyer and Forrest Pierce.

 She continued her education at the University of Missouri in Kansas City where she studied with James Mobberley, Paul Rudy, Chen Yi, Zhou Long, and at the
University of California, Santa Cruz where she graduated with a Doctor of Musical Arts degree, studying with Ben Leeds Carson, David Cope, Karlton Hester, David
Evan Jones, Hi Kyung Kim, Paul Nauert and Peter Elsea.
</item 17>

<item 18>
Aloha Dalire
Fabianne Pomaialoha Wong Dalire, known professionally as Aloha Dalire, (June 22, 1950 – August 6, 2014) was an American Hawaiian kumu hula, or master hula
teacher.

 She won the first Miss Aloha Hula as Aloha Wong, in 1971, the same year that the Merrie Monarch Festival was established.

 The Miss Aloha Hula title is hula's top solo wahine (women's) honor.
</item 18>

<item 19>
Alaska Legislature
The Alaska Legislature is the state legislature of the U.S. state of Alaska.

 It is a bicameral institution, consisting of the lower Alaska House of Representatives, with 40 members, and the upper house Alaska Senate, with 20 members.

 There are 40 House Districts (1-40) and 20 Senate Districts (A-T).

 With a total of 60 lawmakers, the Alaska Legislature is the smallest bicameral state legislature in the United States and the second-smallest of all state
legislatures (only the 49-member unicameral Nebraska Legislature is smaller).

 There are no term limits for either chamber.
</item 19>

<item 20>
Susan Combs
Susan Combs (born February 26, 1945) is a Republican politician from the U.S. state of Texas, who served from 2007 to 2015 as the state's Comptroller of Public
Accounts.

 Prior to her tenure as Comptroller, Combs had served two terms as Commissioner of the Texas Department of Agriculture from 1999–2007, taking the reins as the
first woman elected to that office in 1998.

 Combs also served two terms in the Texas House of Representatives.

 On July 10, 2017, Combs was nominated by U.S. President Donald Trump to be the Assistant Secretary of the Interior for Policy, Management and Budget.
</item 20>
=== END ITEM id=3724f3c4928bf96d ===

=== ITEM id=29abe6763ce64c3d ===
Gold sentences and facts:
Sentence 0: Haringey Heartlands is a currently ongoing urban regeneration project in the London Borough of Haringey, in north London, England.
  Fact 0.0: Haringey Heartlands is an urban regeneration project.
  Fact 0.1: Haringey Heartlands is currently ongoing.
  Fact 0.2: Haringey Heartlands is in the London Borough of Haringey.
  Fact 0.3: The London Borough of Haringey is in north London, England.
Sentence 1: The Mall Wood Green is a large shopping centre and residential complex in Wood Green, north London.
  Fact 1.0: The Mall Wood Green is a large shopping centre.
  Fact 1.1: The Mall Wood Green is a residential complex.
  Fact 1.2: The Mall Wood Green is in Wood Green, north London.

Retrieved items:
<item 1>
The Mall Wood Green
The Mall Wood Green is a large shopping centre and residential complex in Wood Green, north London.

 It is generally still referred to by its former name of Wood Green Shopping City; the signage on the building still uses that name.
</item 1>

<item 2>
White Hart Lane Community Sports Centre
White Hart Lane Community Sports Centre, also known as the New River Stadium is a rugby league and athletics stadium in Wood Green, Haringey, north London,
England that is home to London Skolars rugby league club, Enfield and Haringey Athletic Club, Wood Green Weightlifting Club, Hashtag United F.C. (YouTube based
football club), Haringey Rhinos rugby union club, Haringey Cycling Club, and the Next Level Football League.
</item 2>

<item 3>
Winter Hill (North West England)
Winter Hill is a hill on the border of the boroughs of Chorley, Blackburn with Darwen and Bolton, in North West England.

 It is located on Rivington Moor, Chorley and is 1496 ft high.

 Part of the West Pennine Moors, it is a popular walking area, and has been the site of mining activity, aeroplane disasters and murders.
</item 3>

<item 4>
Haringey Heartlands
Haringey Heartlands is a currently ongoing urban regeneration project in the London Borough of Haringey, in north London, England.

 The site is located west of Shopping City in Wood Green.

 The aim of the development is "to create a vibrant and attractive new urban quarter which acts as the civic and cultural Heart of Haringey, integrating with
and benefiting wider communities."
</item 4>

<item 5>
London Skolars
London Skolars R.L.F.C. are a professional rugby league club based at the New River Stadium, Wood Green, Haringey in north London.

 They were founded in 1995 and have been professional since 2003, operating in the Kingstone Press League 1 in the 2015 season.

 They also run an A-team (formerly known as "Haringey Hornets") that play in the South Premier Division of the Rugby League Conference.
</item 5>

<item 6>
North York Ski Centre
North York Ski Centre (also known as the Earl Bales Ski & Snowboard Centre) is a small alpine skiing hill located in Earl Bales Park, close to the intersection
of Bathurst Street and Sheppard Avenue in Toronto.

 It features one quad chair and a rope tow, serving three intermediate slopes and one beginner slope.

 It is one of two ski hills located within the boundaries of Toronto, the other being the Centennial Park.

 The hills is a natural formation from the edge of the Don River.
</item 6>

<item 7>
Doughty Street
Doughty Street is a broad tree lined street in the Holborn district of the London Borough of Camden.

 The southern part is a continuation of the short John Street, which comes off Theobald's Road.

 The northern part crosses Guilford Street and ends at Mecklenburgh Square.

 The street is named after a landlord of the area at the time it was built, Henry Doughty.
</item 7>

<item 8>
Alexandra Palace railway station
Alexandra Palace railway station (originally named Wood Green and later Wood Green (Alexandra Park)) is in the London Borough of Haringey in north London, and
is in Zone 3.

 The station, and all trains serving it, are operated by Great Northern.

 Trains mostly go to and from Moorgate on weekdays and weekends.
</item 8>

<item 9>
Westminster St Margaret and St John
St Margaret was an ancient parish in the City and Liberty of Westminster and the county of Middlesex.

 It included the core of modern Westminster, including the Palace of Westminster and the area around, but not including Westminster Abbey.

 In 1727 it was divided into St Margaret's and St John's, to coincide with the building of the Church of St John the Evangelist, constructed by the Commission
for Building Fifty New Churches in Smith Square to meet the demands of the growing population, but there continued to be a single vestry for the parishes of St
Margaret and St John.

 This was reformed in 1855 by the Metropolis Management Act, and the two parishes formed the Westminster District until 1887.

 In 1889 St Margaret and St John became part of the County of London.

 The vestry was abolished in 1900, to be replaced by Westminster City Council, but St Margaret and St John continued to have a nominal existence until 1922.
</item 9>

<item 10>
Wood Green tube station
Wood Green is a London Underground station on the Piccadilly line.

 The station is between Turnpike Lane and Bounds Green stations and is in Travelcard Zone 3.

 It is located at junction of High Road, Wood Green and Lordship Lane.

 It serves Wood Green Shopping City and the nearby Haringey Council administrative complex as well as a densely populated residential area.

 It is also the closest tube station to the Alexandra Palace Venue.
</item 10>

<item 11>
Haringey London Borough Council
Haringey London Borough Council is the local authority for the London Borough of Haringey in Greater London, England.

 It is a London borough council, one of 32 in the United Kingdom capital of London.

 Haringey is divided into 19 wards, each electing three councillors.

 Haringey London Borough Council comprises 48 Labour Party councillors, and 9 Liberal Democrats.

 The council was created by the London Government Act 1963 and replaced three local authorities: Hornsey Borough Council, Tottenham Borough Council and Wood
Green Borough Council.

 The next election to the authority will be in 2018.
</item 11>

<item 12>
Wood Green Town F.C.
Wood Green Town Football Club was a football club based in Tottenham in the London Borough of Haringey, England.

 Formed in 1911 as a breakaway from Tufnell Park, they merged with Edmonton (a descendent of Tufnell Park) in 1973 to form Edmonton & Haringey.

 During their history the club were known as Tufnell Spartans, Wood Green, Wood Green Town and Haringey Borough.
</item 12>

<item 13>
Wood Green War Memorial
The Wood Green War Memorial is located on the High Road, Wood Green, in the London Borough of Haringey.

 It was erected in 1920 and paid for by public subscription of the people of Wood Green to remember the men of the area who died during the First World War.

 It was subsequently adapted to include the dead of the Second World War.

 It is grade II listed with Historic England.
</item 13>

<item 14>
Heartlands High School
Heartlands High School is a state secondary school located in Wood Green in the London Borough of Haringey.

 It welcomed its first students in September 2010.

 The headteacher is Mr. Simon Garrill.
</item 14>

<item 15>
Heritage Hospital
Heritage Hospital is a hospital located in Tarboro, North Carolina.

 It is a part of the University Health Systems of Eastern Carolina (UHSEC).

 Edgecombe General Hospital opened as a county-owned hospital in 1916.

 It succeeded Pittman Hospital, which opened in 1901.

 In 1959, the Hill-Burton Act helped combine Edgecombe General Hospital, with three other facilities.

 Edgecombe County sold the hospital to Hospital Corporation of America (HCA) in 1982.

 HCA opened a 127-bed facility in 1985, named Heritage Hospital.

 UHSEC bought Heritage Hospital in 1998 from HCA.

 The hospitals focus is as a community hospital.

 The hospital has 101 general and 16 rehabilitation hospital beds.

 It has five Shared Inpatient/Ambulatory Surgery, two Endoscopy, and one C-Section operating rooms.
</item 15>

<item 16>
Pavis Wood
Pavis Wood is an area of woodland on a hill located near Hastoe in Tring, north-western Hertfordshire, England.

 A point on its eastern slopes is the highest point in the county of Hertfordshire at 244 m (801 ft).

 The area is often considered as ancient woodland containing a wide variety of plants such as the yellow pimpernel and wood melick.

 A bridleway crosses the woodland which can be accessed throughout the year as well as the Ridgeway National Trail which is dominated mainly by beech, oak and
ash.
</item 16>

<item 17>
Colne
Colne is a town and civil parish in Lancashire, England, six miles north-east of Burnley, 25 miles east of Preston, 25 miles north of Manchester and 30 miles
west of Leeds.

 It is a market town and the cross allowing a market to be held there dates to the 15th century.

 The cross was originally in the Parish Church yard, but has been relocated in Market St, the main road through the town centre.
</item 17>

<item 18>
Hounsfield Heights/Briar Hill, Calgary
Hounsfield Heights/Briar Hill is an inner suburban neighbourhood in northwest Calgary, Alberta, Canada.

 Located north of the Hillhurst and West Hillhurst communities, the boundaries of the district are 16th Avenue N (Trans-Canada Highway)to the north; 14th Street
W to the east; Lane north of 7th Avenue N to 19th Street W and 8th Avenue N to the south; and Crowchild Trail, 12th Avenue N, Juniper Road, and 22nd Street W to
the west.

 Lions Park C-Train station is located within the community.

 The community is built on an escarpment and is popular for its views of downtown to the south and the Rocky Mountains to the west.
</item 18>

<item 19>
Harris Museum
The Harris Museum, Art Gallery & Preston Free Public Library is a Grade I listed museum building in Preston.
</item 19>

<item 20>
St Anne Within the Liberty of Westminster
St Anne Within the Liberty of Westminster, also known as St Anne Soho, was a civil parish in the metropolitan area of London, England.

 The creation of the parish accompanied the building of St Anne's Church, Soho to meet the demands of the growing population.

 The parish was formed in 1687 from part of the ancient parish of St Martin in the Fields in the Liberty of Westminster and county of Middlesex.

 It included the eastern section of the contemporary districts of Soho to the north of Shaftesbury Avenue and Chinatown to the south of it.

 Initially controlled by a select vestry, the parish was governed by an open vestry of all inhabitants until 1855, when the vestry was superseded for most
purposes by the Strand District Board of Works.

 In 1889 the parish became part of the County of London and in 1900 the local authority became Westminster City Council.

 The parish continued to have nominal existence until 1922.
</item 20>
=== END ITEM id=29abe6763ce64c3d ===

=== ITEM id=8e9007b200eb3318 ===
Gold sentences and facts:
Sentence 0: The official music video for the song was directed by P.R. Brown and produced by Steve Lamar . The video was filmed along the Californian coast at The Inn at Newport Ranch , a resort and cattle ranch to the north of San Francisco . It features Brown and his duet partner Lauren Alaina singing along the coast . It was released on May 14 , 2017 . An earlier lyric video was first released on May 4 , 2017 , and shows Brown and Alaina cruising down a road .
  Fact 0.0: The official music video for the song was directed by P.R. Brown.
  Fact 0.1: The official music video for the song was produced by Steve Lamar.
  Fact 0.2: The video was filmed along the Californian coast at The Inn at Newport Ranch.
  Fact 0.3: The Inn at Newport Ranch is a resort and cattle ranch.
  Fact 0.4: The Inn at Newport Ranch is north of San Francisco.
  Fact 0.5: The video features Brown and his duet partner Lauren Alaina singing along the coast.
  Fact 0.6: The video was released on May 14, 2017.
  Fact 0.7: An earlier lyric video was first released on May 4, 2017.
  Fact 0.8: The earlier lyric video shows Brown and Alaina cruising down a road.

Retrieved items:
<item 1>
What Ifs
What Ifs - wikipedia What Ifs Jump to : navigation , search `` What Ifs '' Single by Kane Brown featuring Lauren Alaina from the album Kane Brown Released
February 6 , 2017 ( 2017 - 02 - 06 ) Format Digital download Genre Country Length 3 : 08 Label RCA Nashville Songwriter ( s ) Kane Brown Matthew McGinn Jordan
Schmidt Producer ( s ) Dann Huff Kane Brown singles chronology `` Thunder in the Rain '' ( 2016 ) `` What Ifs '' ( 2017 ) `` Heaven '' ( 2017 ) `` Thunder in
the Rain '' ( 2016 ) `` What Ifs '' ( 2017 ) `` Heaven '' ( 2017 ) Lauren Alaina singles chronology `` Road Less Traveled '' ( 2016 ) Road Less Traveled 2016 ``
What Ifs '' ( 2017 ) What Ifs2017 `` Doin ' Fine '' ( 2017 ) Doin ' Fine 2017 `` What Ifs '' is a song recorded by American country music singer Kane Brown
featuring Lauren Alaina for his self - titled debut album .
</item 1>

<item 2>
Flight (Grey's Anatomy)
I 've done very little greenscreen work , but it 's just a pooper . I do n't care how much you blow that fan on my face , there 's not a helicopter coming at me
. It 's really hard to manufacture the clear reality of what that is , but when you are on a mountain and you are freezing , you 're freezing . '' -- Oh 's
impressions on shooting in the mountains The episode was written by Shonda Rhimes , and directed by Rob Corn . Featured music included The Paper Kites ' ``
Featherstone '' and Feist 's ' Graveyard `` . Filming took place in Big Bear Lake , California , a location previously used in the seventh season for Yang and
Shepherd 's fishing trip . Commenting on the filming conditions , Leigh said : `` It would rain and be sunny and hot . I never died before ( on camera ) . That
sounds funny saying that . I think everyone has an emotional wellspring and that happened to be a moment where I was sprung . Everybody was very accommodating
-- the crew , cast .
</item 2>

<item 3>
Stranger Things
Director of photography Tim Ives shot the first season with Leica lens and the 6K Red Scarlet Dragon to `` make sure that our images had the soft and round
tones that are in ' 80s films '' ; this is achieved through digital image processing . Ives said that these cameras allow them to create an adaptable quality to
the recorded film that is adaptable to a wide range of viewing experiences , including support for newer and future television technologies such as high dynamic
range video that was just becoming adopted at the time of filming . Filming for the second season began on November 7 , 2016 , once again in and around the
Atlanta Metro area . While parts of Season 2 were set in Pittsburgh , Pennsylvania , these were actually filmed in downtown Atlanta , with skylines of
Pittsburgh added in post-production . Andrew Stanton , director of Pixar 's Finding Nemo and WALL - E , directed the fifth and sixth episodes of the second
season . Levy stated that Stanton was a big fan of the show and called up Levy , offering his directorial abilities for the show . Rebecca Thomas directed the
seventh episode of the season .
</item 3>

<item 4>
Released on 11 August 2001, the “Can’t Get You Out of My Head” video opens with Kylie Minogue driving a De Tomaso Mangusta across a futuristic bridge while
singing the “la la la” hook. It then shows dancers in black-and-white costumes, joined by Minogue in a white tracksuit. Director Shadforth drew on Garbage’s
“Special” video for the driving shots. The video also reworks past “alien” speculation about Minogue’s appearance
</item 4>

<item 5>
The “21 Guns” video topped VH1’s Top 20 Countdown on August 22 and September 19, 2009, and won three 2009 MTV Video Music Awards: Best Rock Video, Best
Direction, and Best Cinematography. Band members and characters Christian (Josh Boswell) and Gloria (Lisa Stelly) shelter in a room after a bank robbery as
police fire inside. Unharmed, they embrace as the room goes dark, recreating the album cover. The
</item 5>

<item 6>
What Ifs
Jump up ^ `` Country Airplay '' . Billboard . March 4 , 2017 . Jump up ^ Asker , Jim ( October 10 , 2017 ) . `` Kane Brown 's ' What Ifs ' Featuring Lauren
Alaina Tops Hot Country Songs , Stopping Sam Hunt 's Record Run '' . Billboard . Jump up ^ Bjorke , Matt ( October 17 , 2017 ) . `` Top 30 Digital Country Chart
: October 17 , 2017 '' . Roughstock . Retrieved October 17 , 2017 . ^ Jump up to : `` American single certifications -- Kane Brown -- What Ifs '' . Recording
Industry Association of America . Retrieved October 17 , 2017 . If necessary , click Advanced , then click Format , then select Single , then click SEARCH Jump
up ^ Rau , , Nate ( January 4 , 2018 ) . `` Revealed : Country music 's most listened to artists in 2017 '' . Tennessean . USA Today . Jump up ^ Bjorke , Matt (
January 3 , 2018 ) .
</item 6>

<item 7>
What Ifs
According to Brown , another song was going to be used in the album , however , he was asked so much about `` What Ifs '' on social media that it was then
decided that the song should be included in the album . Composition ( edit ) The song is in the key of G minor with a moderately fast tempo of approximately 126
beats per minute . It follows the chord progression Gm - B ♭ - F. Brown 's vocals range from F - B ♭ . Commercial performance ( edit ) The song sold 6,000
downloads in the US the week the album was released on December 2 , 2016 , allowing it to chart at number 37 on the US Billboard Hot Country Songs chart . The
song first entered the US Billboard Country Airplay chart for the week of March 4 , 2017 at number 60 . It reached No. 1 on Hot Country Songs in October 2017 ,
ending the record breaking 34 - week reign of Sam Hunt 's `` Body Like a Back Road '' . The song is the first No. 1 on the chart for both Brown and Alaina .
</item 7>

<item 8>
What Ifs
The song was released with the album through RCA Nashville and was serviced to radio as the third single on February 6 , 2017 . Contents ( hide ) 1 Background 2
Composition 3 Commercial performance 4 Music video 5 Chart performance 5.1 Weekly charts 5.2 Year - end charts 6 Certifications and sales 7 References
Background ( edit ) The song was written by Brown with Matthew McGinn and Jordan Schmidt . The song is about a couple where the question `` what if '' is asked
repeatedly about what would happen in their relationship . It features a duet with Lauren Alaina , a school friend from Lakeview - Fort Oglethorpe High School
when he was living in Fort Oglethorpe , Georgia . According to Brown , the song was initially not intended to be a duet , he said : `` Once we decided on adding
a woman to `` What Ifs , '' I knew that I wanted Lauren to sing it , and , of course , she killed it . ''
</item 8>

<item 9>
What Ifs
Jump up ^ `` Kane Brown Chart History ( Canada Country ) '' . Billboard . Retrieved November 14 , 2017 . Jump up ^ `` Kane Brown Chart History ( Hot 100 ) '' .
Billboard . Retrieved October 24 , 2017 . Jump up ^ `` Kane Brown Chart History ( Country Airplay ) '' . Billboard . Retrieved October 17 , 2017 . Jump up ^ ``
Kane Brown Chart History ( Hot Country Songs ) '' . Billboard . Retrieved October 10 , 2017 . Jump up ^ `` Country Airplay Songs -- Year - End 2017 '' .
Billboard . Retrieved December 18 , 2017 . Jump up ^ `` Hot Country Songs -- Year - End 2017 '' . Billboard . Retrieved December 18 , 2017 . Jump up ^ `` Hot
100 Songs -- Year - End 2017 '' . Billboard . Retrieved December 12 , 2017 . Jump up ^ `` Canadian single certifications -- Kane Brown -- What Ifs '' . Music
Canada .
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
21 Guns (song)
After spending the previous week at number 3 , the video peaked at number one on VH1 Top 20 Countdown on August 22 , 2009 and again on September 19 , 2009 . It
also won `` Best Rock Video '' , `` Best Direction in a Video '' and `` Best Cinematography in a Video '' for the 2009 MTV Video Music Awards . The video takes
place with the band and the album 's two protagonists Christian ( Josh Boswell ) and Gloria ( Lisa Stelly ) taking refuge in a white room after robbing a bank .
The police arrive outside the room and open fire through the window , to the couple 's terror . As bullets rain through the room , the band continues playing .
Gloria picks up the phone and throws it into a fish tank . As the bullets continue to fly and tear apart the room , Christian and Gloria become calm and walk
toward each other , unharmed by the bullets . They embrace and kiss as the room goes dark , recreating the 21st Century Breakdown cover art . As the song ends ,
the room lights up again , and they are still uninjured .
</item 11>

<item 12>
Can't Get You Out of My Head
The music video served as an inspiration for Morley while writing his book Words and Music : the history of pop in the shape of a city . In the book , Morley ``
turned the lonely drive she ( Minogue ) made in the song 's video towards a city ( ... ) into a fictional history of music , '' referring to the opening
sequence of the music video . The critic takes a ride with Minogue through a city and encounters various musicians and artists like the ghost of Elvis Presley ,
and Madonna , Kraftwerk , and ( Ludwig ) Wittgenstein . Academics Diane Railton and Paul Weston , in their 2005 essay Naughty Girls and Red Blooded Women (
Representations of Female Heterosexuality in Music Video ) , contrasted the music video of `` Ca n't Get You Out of My Head '' with that of American singer
Beyoncé 's 2003 single `` Baby Boy . ''
</item 12>

<item 13>
What Ifs
Music Canada . Retrieved February 8 , 2018 . Preceded by `` Body Like a Back Road '' by Sam Hunt Billboard Hot Country Songs number - one single October 21 --
November 11 , 2017 Succeeded by `` When It Rains It Pours '' by Luke Combs Preceded by `` All the Pretty Girls '' by Kenny Chesney Billboard Country Airplay
number - one single October 28 , 2017 Kane Brown Studio albums Kane Brown ( 2016 ) EPs Closer ( 2015 ) Chapter 1 ( 2016 ) Singles `` Do n't Go City on Me '' ``
Used to Love You Sober '' `` What Ifs '' `` Heaven '' Lauren Alaina Studio albums Wildflower Road Less Traveled EPs Lauren Alaina Singles `` Like My Mother Does
'' `` Georgia Peaches '' `` Eighteen Inches '' `` Barefoot and Buckwild '' `` Next Boyfriend '' `` Road Less Traveled '' `` Doin ' Fine '' Other singles `` My
Grown Up Christmas List '' `` What Ifs '' Retrieved from `` https://en.wikipedia.org/w/index.
</item 13>

<item 14>
I Am Not a Robot
Music video ( edit ) Diamandis in the music video for `` I Am Not a Robot '' The music video for `` I Am Not a Robot '' was directed by Rankin & Chris Cottam
and was released onto YouTube on 24 June 2009 . The music video features Diamandis in five scenes : one with her covered in black oil and glitter , one made -
up in black , green and pink body paint , one with diamond lips and eyelids , one with the green , pink , and black body paint smeared , and lastly just her as
her normal self . Each sequence shows Diamandis in the centre of the screen with either a starry , grey , white or black background whilst singing to the camera
. Diamandis explained in an interview on Scott Mills 's BBC Radio 1 show that the black oil reacted to her skin and it took forty minutes to rub off . It also
took her eighteen hours to get all of her make - up done for the video . An alternative version of the video was shot on Los Angeles ' Hollywood Boulevard and
released on 14 April 2010 .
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
I Am Not a Robot
The music video starts with an unfocused view of headlights on a road . It zooms out to show Diamandis with white painted hair , and a white dress with one
feathered sleeve , on the Hollywood Walk of Fame . Diamandis walks down the street while singing the song , and blurred - face bystanders around her make way ,
stare , or go their way . Near the end , the camera shows Diamandis 's white heels and white paint on her legs . At the end , Diamandis laughs , the camera
follows her , and reveals the camera crew and the window of a shop .
</item 16>

<item 17>
What Ifs
Taste of Country . ^ Jump up to : Konicki , Lisa ( February 8 , 2017 ) . `` Kane Brown 's Current Single , `` What Ifs , '' With Lauren Alaina Almost Did n't
Make The Album `` . Nash Country Daily . Jump up ^ Freeman , Jon ( December 2 , 2016 ) . `` Kane Brown on Personal New Album , Why He Wo n't Sing First Hit :
Ram Report '' . Rolling Stone . ^ Jump up to : Asker , Jim ( October 17 , 2017 ) . `` Kane Brown Becomes First Artist To Simultaneously Lead Five Country Charts
'' . Billboard . Jump up ^ `` ' What Ifs ' sheet music '' . MusicNotes.com . Retrieved 5 February 2018 . Jump up ^ Bjorke , Matt ( December 13 , 2016 ) . `` Top
30 Digital Country Singles Chart : December 13 , 2016 '' . Roughstock . Retrieved February 5 , 2017 . Jump up ^ `` Country Airplay '' . Billboard .
</item 17>

<item 18>
What Ifs
wikipedia.org/w/index.php?title=What_Ifs&oldid=838232791 '' Categories : 2016 songs 2017 singles Kane Brown songs Lauren Alaina songs RCA Records Nashville
singles Vocal duets Song recordings produced by Dann Huff Songs written by Jordan Schmidt Billboard Hot Country Songs number - one singles Hidden categories :
Music infoboxes with deprecated parameters Articles with hAudio microformats Singlechart usages for Canada Singlechart called without song Singlechart usages
for Billboardcanadacountry Singlechart usages for Billboardhot100 Singlechart usages for Billboardcountryairplay Singlechart usages for Billboardcountrysongs
Certification Table Entry usages for Canada Certification Table Entry usages for United States Talk Contents About Wikipedia Español Edit links This page was
last edited on 25 April 2018 , at 18 : 59 . About Wikipedia
</item 18>

<item 19>
“What Ifs” is a country duet by Kane Brown and Lauren Alaina, released in 2017 as the third single from Brown’s self-titled debut album. Written by Brown,
Matthew McGinn, and Jordan Schmidt, it explores uncertainties in a relationship. The former school friends recorded the duet after Brown requested Alaina’s
participation. The song topped Billboard’s Hot Country Songs chart in October 2017, ending Sam Hunt’s 34-week run, and also reached No.
</item 19>

<item 20>
What Ifs
Jump up ^ Bjorke , Matt ( January 3 , 2018 ) . `` Top 30 Country Digital Singles Chart : January 3 , 2018 '' . Roughstock . Retrieved January 14 , 2017 . ^ Jump
up to : Bjorke , Matt ( March 6 , 2018 ) . `` The Top 30 Digital Country Singles : March 5 , 2018 '' . Roughstock . Retrieved March 11 , 2018 . Jump up ^ ``
Watch Kane Brown , Lauren Alaina 's Picturesque ' What Ifs ' Video '' . Rolling Stone . May 15 , 2017 . Jump up ^ Kimble , Lindsay ( May 4 , 2017 ) . `` From
Middle School Chorus to Nashville , Kane Brown and Lauren Alaina Team Up for Duet ' What Ifs ' '' . Jump up ^ `` Kane Brown Chart History ( Canadian Hot 100 )
'' . Billboard . Retrieved October 24 , 2017 . Jump up ^ `` Kane Brown Chart History ( Canada Country ) '' . Billboard .
</item 20>
=== END ITEM id=8e9007b200eb3318 ===
