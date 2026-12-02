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

=== ITEM id=c3fc90101bb13134 ===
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
2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Australian Open men 's singles drawsheets Pre-Open era 1905 1906 1907 1908 1909 1910 1911 1912 1913
1914 1915 1916 -- 1918 ( WWI ) 1919 1920 1921 1922 1923 1924 1925 1926 1927 1928 1929 1930 1931 1932 1933 1934 1935 1936 1937 1938 1939 1940 1941 -- 1945 ( WWII
) 1946 1947 1948 1949 1950 1951 1952 1953 1954 1955 1956 1957 1958 1959 1960 1961 1962 1963 1964 1965 1966 1967 1968 Open era 1969 1970
</item 1>

<item 2>
2018 Australian Open – Men's Singles
5 29 R Gasquet 6 6 6 Q L Sonego 6 7 6 7 Q L Sonego R Haase 5 7 5 29 R Gasquet 5 WC S-w Kwon R Federer 6 7 6 J-L Struff 6 6 6 J-L Struff 6 A Bedene R Federer 6 6
7 R Federer 6 6 6 References ( edit ) General Draw Specific Jump up ^ `` Roger Federer wins sixth Australian Open and 20th Grand Slam title '' . BBC Sport. 28
January 2018 . Retrieved 7 February 2018 . Jump up ^ `` Federer wins record 20th Grand Slam title with five - set win over Cilic '' . tennis.com. 28 January
2018 . Retrieved 28 January 2018 . Jump up ^ `` Roger Federer wins Australian Open and 20th major after beating Marin Cilic '' . CNN.com. 29 January 2018 .
Retrieved 7 February 2018 .
</item 2>

<item 3>
2018 Australian Open – Men's Singles
7 6 12 JM del Potro LL P Polansky 6 6 K Khachanov 6 7 F Tiafoe 12 JM del Potro 6 7 6 6 12 JM del Potro 6 6 6 Section 8 ( edit ) First Round Second Round Third
Round Fourth Round 13 S Querrey 6 6 6 F López 13 S Querrey 6 6 R Albot 6 5 M Fucsovics 6 7 6 M Fucsovics 6 6 7 M Fucsovics 6 6 6 N Kicker 6 6 6 N Kicker J
Thompson 6 6 N Kicker 6 7 7 L Lacko 6 7 6 7 L Lacko 5 6 5 22 M Raonic 7 5 6 M Fucsovics 6 29 R Gasquet 6 6 7 R Federer 6 7 6 B Kavčič 5 29 R Gasquet 6 6 6 Q L
Sonego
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
Goffin 6 6 6 6 Q M Bachinger 7 7 D Goffin 6 6 6 J Benneteau 6 7 6 6 J Benneteau 7 6 7 T Daniel 7 6 J Benneteau 6 6 E Donskoy 6 6 6 25 F Fognini 6 6 6 F Mayer E
Donskoy 6 H Zeballos 5 25 F Fognini 6 6 6 25 F Fognini 6 6 7 25 F Fognini 19 T Berdych 6 6 6 19 T Berdych 6 6 6 WC A de Minaur 6 0 19 T Berdych 6 6 6 G García
López 6 6 6 6 G García López 6 B Paire 0 7 19 T Berdych 6 6 6 K Khachanov 7 7 6 12 JM del Potro LL P Polansky 6 6 K
</item 5>

<item 6>
2018 Australian Open – Men's Singles
30 A Rublev 6 Q Y Bhambri 6 M Baghdatis 7 D Ferrer 5 7 7 30 A Rublev 6 6 6 6 30 A Rublev 7 6 6 6 6 G Dimitrov 7 7 7 17 N Kyrgios 6 6 6 17 N Kyrgios 6 6 6 6 R
Dutra Silva 17 N Kyrgios 7 6 7 V Troicki 6 6 6 6 V Troicki 5 6 WC A Bolt 7 6 17 N Kyrgios 7 7 7 S Tsitsipas 6 15 J-W Tsonga 6 6 6 6 D Shapovalov 6 6 7 D
Shapovalov 6 6 6 5 Q K King 15 J-W Tsonga 6 7 7 15 J-W Tsonga 6 6 6 Section 4 ( edit ) First Round Second Round Third Round Fourth Round 11 K Anderson 7 6 K
Edmund 6
</item 6>

<item 7>
2018 Australian Open – Men's Singles
6 5 D Thiem 6 6 7 20 R Bautista Agut 5 5 T Sandgren 6 7 6 6 F Verdasco 6 7 7 F Verdasco 6 6 6 C-M Stebe 0 M Marterer 6 7 6 M Marterer 6 6 6 M Marterer 7 5 6 J
Chardy 6 T Sandgren 5 6 7 7 T Sandgren 6 7 6 T Sandgren 6 6 6 PR R Berankis 6 6 9 S Wawrinka 9 S Wawrinka 6 6 7 Section 6 ( edit ) First Round Second Round
Third Round Fourth Round 14 N Djokovic 6 6 6 D Young 14 N Djokovic 6 6 6 G Monfils 6 7 6 G Monfils 6 Q J Munar 6 14 N Djokovic 6 6 6 WC T Smyczek 6 6 6 6 21 A
</item 7>

<item 8>
2018 Australian Open – Men's Singles
Milan Retrieved from `` https://en.wikipedia.org/w/index.php?title=2018_Australian_Open_ -- _Men % 27s_Singles&oldid = 833748370 '' Categories : 2018 Australian
Open Australian Open ( tennis ) by year -- Men 's Singles 2018 ATP World Tour Hidden categories : Pages using div col without cols and colwidth parameters Pages
using Columns - list with deprecated parameters Talk Contents About Wikipedia Català Čeština Dansk Deutsch Español Français Italiano Magyar Nederlands 日本 語
Norsk Polski Русский Slovenščina Српски / srpski Suomi Türkçe Українська Tiếng Việt 中文 11 more Edit links This page was last edited on 2 April 2018 , at 06 : 44
. Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of
Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc.
</item 8>

<item 9>
2018 Australian Open – Men's Singles
29 January 2018 . Retrieved 7 February 2018 . Jump up ^ `` Roger Federer beats Marin Cilic to win Australian Open 2018 men 's singles final -- as it happened ''
. Guardian . 28 January 2018 . Retrieved 7 February 2018 . Jump up ^ `` From Milan To Melbourne , Chung Keeps Surging '' . atpworldtour.com. 24 January 2018 .
Retrieved 24 January 2018 . Jump up ^ Ryan , Peter ( 2018 - 01 - 23 ) . `` Hyeon Chung takes South Korean tennis to the world '' . The Sydney Morning Herald .
Retrieved 2018 - 01 - 24 . Jump up ^ `` Five takeaways from Hyeon Chung 's Aussie Open win over Novak Djokovic '' . Tennis.com. 22 January 2018 . Retrieved 23
January 2018 . Australian Open ( Open Era ) singles drawsheets Men 's singles 1969 1970 1971 1972 1973 1976 1977 Jan
</item 9>

<item 10>
2018 Australian Open – Men's Singles
1965 1966 1967 1968 Open era 1969 1970 1971 1972 1973 1976 1977 1977 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998
1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Australian Open men 's singles champions ( 1969 ) Rod Laver ( 1970 )
Arthur Ashe ( 1971 ) Ken Rosewall ( 1972 ) Ken Rosewall ( 1973 ) John Newcombe ( 1974 ) Jimmy Connors ( 1975 ) John Newcombe ( 1976 ) Mark Edmondson ( 1977 (
Jan ) ) Roscoe Tanner ( 1977 ( Dec ) ) Vitas Gerulaitis (
</item 10>

<item 11>
2018 Australian Open – Men's Singles
A Dolgopolov 7 6 6 A Dolgopolov 7 PR A Haider - Maurer 6 A Dolgopolov 7 6 6 M Ebden 6 6 6 M Ebden 6 16 J Isner 6 Section 2 ( edit ) First Round Second Round
Third Round Fourth Round 10 P Carreño Busta 7 7 6 WC J Kubler 5 6 5 10 P Carreño Busta 6 G Simon 7 6 6 G Simon 0 M Copil 5 10 P Carreño Busta 7 7 7 Q S Caruso 7
6 5 23 G Müller 6 6 5 5 M Jaziri 6 6 7 6 M Jaziri 5 7 6 F Delbonis 5 23 G Müller 7 6 6 6 23 G Müller 7 6 6 10 P Carreño Busta 7 6 6 31 P Cuevas 7 6 7 6 M Čilić
6
</item 11>

<item 12>
2018 Australian Open – Men's Singles
1970 1971 1972 1973 1976 1977 Jan Dec 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005
2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Women 's singles 1969 1970 1971 1972 1973 1976 1977 Jan Dec 1978 1979 1980 1981 1982 1984 1985 1986
1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012
</item 12>

<item 13>
2018 Australian Open – Men's Singles
2018 Australian Open -- men 's singles - wikipedia 2018 Australian Open -- men 's singles Jump to : navigation , search Men 's Singles 2018 Australian Open
Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2 , 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 Details Draw 128 ( 16 Q / 8 WC ) Seeds 32 Events Singles
men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 Australian Open 2019
→ Main article : 2018 Australian Open Roger Federer was the defending champion and successfully defended his title , defeating Marin Čilić in the final , 6 -- 2
, 6 -- 7 , 6 -- 3 , 3 -- 6 , 6 -- 1 . It was Federer 's 20th Grand Slam singles title and record - equalling sixth Australian Open men 's singles title ( tied
with Roy Emerson and Novak Djokovic ) .
</item 13>

<item 14>
2018 Australian Open – Men's Singles
1 ( edit ) First Round Second Round Third Round Fourth Round R Nadal 6 6 6 V Estrella Burgos R Nadal 6 6 7 N Jarry 6 L Mayer 6 L Mayer 6 7 6 R Nadal 6 6 6 PR J
Millman 7 6 6 28 D Džumhur B Ćorić 5 PR J Millman 5 6 P Lorenzi 6 6 6 28 D Džumhur 7 6 6 28 D Džumhur 7 6 6 R Nadal 6 6 6 6 24 D Schwartzman 6 5 6 11 24 D
Schwartzman 7 D Lajović 6 7 9 24 D Schwartzman 6 6 6 Q C Ruud 6 6 7 11 Q C Ruud Q Q Halys 6 7 5 9 24 D Schwartzman 6 6 6 6 A Dolgopolov 7 6 6 A Dolgopolov 7 PR
</item 14>

<item 15>
2018 Australian Open – Men's Singles
2 Section 6 4.4. 3 Section 7 4.4. 4 Section 8 5 References Seeds ( edit ) 01 . Rafael Nadal ( Quarterfinals , retired ) 02 . Roger Federer ( Champion ) 03 .
Grigor Dimitrov ( Quarterfinals ) 04 . Alexander Zverev ( Third round ) 05 . Dominic Thiem ( Fourth round ) 06 . Marin Čilić ( Final ) 07 . David Goffin (
Second round ) 08 . Jack Sock ( First round ) 09 . Stan Wawrinka ( Second round ) 10 . Pablo Carreño Busta ( Fourth round ) 11 . Kevin Anderson ( First round )
12 . Juan Martín del Potro ( Third round ) 13 . Sam Querrey ( Second round ) 14 . Novak Djokovic ( Fourth round ) 15 . Jo - Wilfried Tsonga ( Third round ) 16 .
John Isner ( First round ) 17 .
</item 15>

<item 16>
2018 Australian Open – Men's Singles
2003 ) Andre Agassi ( 2004 ) Roger Federer ( 2005 ) Marat Safin ( 2006 ) Roger Federer ( 2007 ) Roger Federer ( 2008 ) Novak Djokovic ( 2009 ) Rafael Nadal (
2010 ) Roger Federer ( 2011 ) Novak Djokovic ( 2012 ) Novak Djokovic ( 2013 ) Novak Djokovic ( 2014 ) Stanislas Wawrinka ( 2015 ) Novak Djokovic ( 2016 ) Novak
Djokovic ( 2017 ) Roger Federer ( 2018 ) Roger Federer 2018 ATP World Tour `` 2017 2019 '' Grand Slam events Australian Open ( S , D , X ) French Open ( S , D ,
X ) Wimbledon ( S , D , X ) US Open ( S , D , X ) ATP World Tour Masters 1000 Indian Wells ( S , D ) Miami ( S , D ) Monte Carlo ( S , D ) Madrid ( S , D ) Rome
( S , D ) Montreal ( S , D ) Cincinnati ( S ,
</item 16>

<item 17>
2018 Australian Open – Men's Singles
John Isner ( First round ) 17 . Nick Kyrgios ( Fourth round ) 18 . Lucas Pouille ( First round ) 19 . Tomáš Berdych ( Quarterfinals ) 20 . Roberto Bautista Agut
( First round ) 21 . Albert Ramos - Viñolas ( Third round ) 22 . Milos Raonic ( First round ) 23 . Gilles Müller ( Third round ) 24 . Diego Schwartzman ( Fourth
round ) 25 . Fabio Fognini ( Fourth round ) 26 . Adrian Mannarino ( Third round ) 27 . Philipp Kohlschreiber ( First round ) 28 . Damir Džumhur ( Third round )
29 . Richard Gasquet ( Third round ) 30 . Andrey Rublev ( Third round ) 31 . Pablo Cuevas ( Second round ) 32 . Mischa Zverev ( First round , retired ) Click on
the seed number of a player to go to their draw section . Qualifying ( edit ) Main article : 2018 Australian Open
</item 17>

<item 18>
2018 Australian Open – Men's Singles
Nadal retained the top ranking by reaching the quarterfinals . This was the first time since the 2008 Wimbledon Championships that two unseeded players ( Chung
Hyeon and Kyle Edmund ) reached the semifinals of the men 's singles event at a Grand Slam tournament , and the first time at the Australian Open since 1999 .
Chung became the first South Korean player to reach the quarterfinals and semifinals of a Grand Slam event . Djokovic 's fourth - round loss to Chung was his
first straight - sets loss at the Australian Open since 2007 . Contents ( hide ) 1 Seeds 2 Qualifying 3 Wildcards 4 Draw 4.1 Key 4.2 Finals 4.3 Top half 4.3. 1
Section 1 4.3. 2 Section 2 4.3. 3 Section 3 4.3. 4 Section 4 4.4 Bottom half 4.4. 1 Section 5 4.4. 2 Section 6 4.4. 3 Section 7 4.4.
</item 18>

<item 19>
2018 Australian Open – Men's Singles
6 6 WC T Smyczek 6 6 6 6 21 A Ramos Viñolas WC A Popyrin 7 WC T Smyczek 6 J Donaldson 21 A Ramos Viñolas 6 6 7 21 A Ramos Viñolas 6 6 6 14 N Djokovic 6 5 6 32 M
Zverev H Chung 7 7 7 H Chung 6 H Chung 7 6 6 WC T Kokkinakis 7 6 D Medvedev 6 D Medvedev 6 6 7 6 H Chung 5 7 6 6 M Kukushkin A Zverev 7 6 6 0 P Gojowczyk 6 6 6
P Gojowczyk 6 T Fabbiano 6 5 A Zverev 6 6 6 A Zverev 6 7 7 Section 7 ( edit ) First Round Second Round Third Round Fourth Round 7 D Goffin 6 6 6 6 Q M Bachinger
7 7 D
</item 19>

<item 20>
2018 Australian Open – Men's Singles
With the win , Federer became the first male player to win at least six titles at two Grand Slam tournaments ( six at the Australian Open and eight at Wimbledon
) . Federer became the oldest man to win a Grand Slam singles title in the Open era since Ken Rosewall in 1972 . The time span between Federer 's first Grand
slam glory at Wimbledon and this latest , almost 15 years , is an Open era record in the men 's singles field . This was also the 10th time that Federer has
defended a Grand Slam title , with the previous time being at the 2008 US Open . Čilić became the first Croatian player to reach a singles final at the
Australian Open . Federer and Rafael Nadal were in contention for the ATP no . 1 singles ranking at the start of the tournament . Nadal retained the top ranking
by reaching the quarterfinals .
</item 20>
=== END ITEM id=c3fc90101bb13134 ===

=== ITEM id=5428a70fad6a5a0c ===
Gold sentences and facts:
Sentence 0: A primary ossification center is the first area of a bone to start ossifying . It usually appears during prenatal development in the central part of each developing bone . In long bones the primary centers occur in the diaphysis / shaft and in irregular bones the primary centers occur usually in the body of the bone . Most bones have only one primary center ( e.g. all long bones ) but some irregular bones such as the os coxa ( hip ) and vertebrae have multiple primary centers .
  Fact 0.0: A primary ossification center is the first area of a bone to start ossifying.
  Fact 0.1: A primary ossification center usually appears during prenatal development.
  Fact 0.2: A primary ossification center usually appears in the central part of each developing bone.
  Fact 0.3: In long bones, the primary centers occur in the diaphysis (shaft).
  Fact 0.4: In irregular bones, the primary centers usually occur in the body of the bone.
  Fact 0.5: Most bones have only one primary center, such as all long bones.
  Fact 0.6: Some irregular bones have multiple primary centers.
  Fact 0.7: The os coxa (hip) is an irregular bone with multiple primary centers.
  Fact 0.8: Vertebrae have multiple primary centers.

Retrieved items:
<item 1>
Ossification center
Ossification center - wikipedia Ossification center Jump to : navigation , search This article needs additional citations for verification . Please help improve
this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2011 ) ( Learn how and when to remove this
template message ) Ossification center X-ray of ossification centers in a child . Details Identifiers Latin centrum ossificationis Dorlands / Elsevier 12227335
TA A02. 0.00. 043 FMA 75436 Anatomical terminology ( edit on Wikidata ) The first step in ossification of the cartilage is that the cartilage cells , at the
point where ossification is commencing and which is termed as an ossification center , enlarge and arrange themselves in rows . The matrix in which they are
imbedded increases in quantity , so that the cells become further separated from each other . A deposit of calcareous material now takes place in this matrix ,
between the rows of cells , so that they become separated from each other by longitudinal columns of calcified matrix , presenting a granular and opaque
appearance .
</item 1>

<item 2>
Retina
The role of Pax6 in eye development was elegantly demonstrated by Walter Gehring and colleagues , who showed that ectopic expression of Pax6 can lead to eye
formation on Drosophila antennae , wings , and legs . The optic vesicle gives rise to three structures : the neural retina , the retinal pigmented epithelium ,
and the optic stalk . The neural retina contains the retinal progenitor cells ( RPCs ) that give rise to the seven cell types of the retina . Differentiation
begins with the retinal ganglion cells and concludes with production of the Muller glia . Although each cell type differentiates from the RPCs in a sequential
order , there is considerable overlap in the timing of when individual cell types differentiate . The cues that determine a RPC daughter cell fate are coded by
multiple transcription factor families including the bHLH and homeodomain factors . In addition to guiding cell fate determination , cues exist in the retina to
determine the dorsal - ventral ( D-V ) and nasal - temporal ( N-T ) axes .
</item 2>

<item 3>
Ossification center
Anatomy , descriptive and applied . the University of California : Lea & Febiger . Development of bone Ossification Triradiate cartilage Limb development Limb
bud Apical ectodermal ridge Zone of polarizing activity Sclerotome Myotome Septum transversum Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Ossification_center&oldid=808049222 '' Categories : Wikipedia articles incorporating text from the 20th edition of
Gray 's Anatomy ( 1918 ) Skeletal system Tissues ( biology ) Hidden categories : Articles needing additional references from May 2011 All articles needing
additional references Medicine infobox template using GraySubject or GrayPage Medicine infobox template using Dorlands parameter Talk About Wikipedia Nederlands
Edit links This page was last edited on 31 October 2017 , at 15 : 42 . About Wikipedia
</item 3>

<item 4>
Ossification center
Here and there the matrix between two cells of the same row also becomes calcified , and transverse bars of calcified substance stretch across from one
calcareous column to another . Thus there are longitudinal groups of the cartilage cells enclosed in oblong cavities , the walls of which are formed of
calcified matrix which cuts off all nutrition from the cells ; the cells , in consequence , atrophy , leaving spaces called the primary areolæ . Types of
ossification centers ( edit ) Section of fetal bone of cat . ir . Irruption of the subperiosteal tissue . p . Fibrous layer of the periosteum . o . Layer of
osteoblasts . im . Subperiosteal bony deposit . There are two types of ossification centers -- primary and secondary . A primary ossification center is the
first area of a bone to start ossifying . It usually appears during prenatal development in the central part of each developing bone . In long bones the primary
centers occur in the diaphysis / shaft and in irregular bones the primary centers occur usually in the body of the bone .
</item 4>

<item 5>
Pax6’s role in eye development is demonstrated by its ability to induce ectopic eyes on Drosophila antennae, wings, and legs. The optic vesicle forms the neural
retina, retinal pigmented epithelium, and optic stalk. Retinal progenitor cells in the neural retina generate seven cell types, differentiating from retinal
ganglion cells first to Müller glia last, with overlapping timelines. bHLH and homeodomain transcription factors guide cell fates, while
</item 5>

<item 6>
Brain
Once neurons have positioned themselves , their axons sprout and navigate through the brain , branching and extending as they go , until the tips reach their
targets and form synaptic connections . In a number of parts of the nervous system , neurons and synapses are produced in excessive numbers during the early
stages , and then the unneeded ones are pruned away . For vertebrates , the early stages of neural development are similar across all species . As the embryo
transforms from a round blob of cells into a wormlike structure , a narrow strip of ectoderm running along the midline of the back is induced to become the
neural plate , the precursor of the nervous system . The neural plate folds inward to form the neural groove , and then the lips that line the groove merge to
enclose the neural tube , a hollow cord of cells with a fluid - filled ventricle at the center . At the front end , the ventricles and cord swell to form three
vesicles that are the precursors of the forebrain , midbrain , and hindbrain .
</item 6>

<item 7>
Human digestive system
It is from these ganglia that many of the gastric plexuses arise . Development ( edit ) Main article : Development of the digestive system Early in embryonic
development , the embryo has three germ layers and abuts a yolk sac . During the second week of development , the embryo grows and begins to surround and
envelop portions of this sac . The enveloped portions form the basis for the adult gastrointestinal tract . Sections of this foregut begin to differentiate into
the organs of the gastrointestinal tract , such as the oesophagus , stomach , and intestines . During the fourth week of development , the stomach rotates . The
stomach , originally lying in the midline of the embryo , rotates so that its body is on the left . This rotation also affects the part of the gastrointestinal
tube immediately below the stomach , which will go on to become the duodenum . By the end of the fourth week , the developing duodenum begins to spout a small
outpouching on its right side , the hepatic diverticulum , which will go on to become the biliary tree .
</item 7>

<item 8>
Oogenesis forms haploid ova from diploid primary oocytes, while spermatogenesis forms haploid spermatozoa from diploid primary spermatocytes; both involve
meiosis and recombination. Offspring’s diploid somatic cells inherit chromosome sets from both parents, while gametes may carry recombined or mutated DNA. In
humans, ova normally carry X and sperm carry X or Y, determining genetic sex; in birds, the ovum determines sex via the ZW system.
</item 8>

<item 9>
Motor neurons develop early in embryonic life, with motor function continuing to mature through childhood. During the fourth week, their axons emerge from the
ventral neural tube’s basal plate, in a region called the motor neuron progenitor domain (pMN). The text also notes that high-frequency motor neuron stimulation
produces a smooth, sustained tetanic contraction as individual twitches merge and tension reaches a plateau.
</item 9>

<item 10>
Vertebrate nervous systems begin when dorsal ectoderm forms the neural plate, which folds into a neural groove and closes as a hollow neural tube. Its front end
forms forebrain, midbrain, and hindbrain vesicles. The forebrain divides into telencephalon (cortex, basal ganglia, related structures) and diencephalon
(thalamus, hypothalamus); the hindbrain divides into metencephalon (cerebellum, pons) and my
</item 10>

<item 11>
Motor neurons arise from the pMN progenitor domain, where Shh-regulated factors include Pax6, OLIG2, Nkx6.1 and Nkx6.2. OLIG2 promotes Ngn2, which drives
cell-cycle exit and further motor-neuron development. Retinoic acid, FGF, Wnt and TGFβ signals interact with 13 Hox factors to specify rostrocaudal identity;
spinal Hox4–11 help assign neurons to
</item 11>

<item 12>
Middle cranial fossa
p. 154 . ISBN 9781437735802 . Additional images ( edit ) Middle cranial fossa at human foetus Base of skull Middle cranial fossa Middle cranial fossa Middle
cranial fossa External links ( edit ) Wikimedia Commons has media related to Middle cranial fossa . Anatomy photo : 22 : os - 0802 at the SUNY Downstate Medical
Center Compound structures of skull Neurocranium Calvaria Diploë Asterion Pterion Stephanion Inion Bregma Lambda Fossae anterior middle posterior cranial cavity
Base of skull Fontanelle anterior posterior sphenoidal mastoid Facial skeleton Nasion Gonion Both dacryon zygomatic arch temporal fossa infratemporal fossa
pterygomaxillary fissure pterygopalatine fossa Foramina of the skull ( and canals , fissures , meatus , and hiatus ) Anterior cranial fossa to Orbit : ethmoidal
foramina anterior posterior to Nasal cavity : olfactory foramina ( CN - I ) foramen cecum Middle cranial fossa to Orbit : optic canal ( CN - II ) superior
orbital fissure ( CN - III ,
</item 12>

<item 13>
As crown-of-thorns starfish mature, gonads fill their arms and extend into the central disk. Yellow, lobed ovaries contain nutrient-rich eggs; testes contain
sperm. In the described region, spawning occurs mainly in December–January, with reproductive success peaking early; populations elsewhere spawn in April–May or
September. Nearby, synchronized spawning promotes fertilization. Embryonic cleavage begins about 1.5 hours after fertilization and reaches 64 cells by 8–9
</item 13>

<item 14>
Human fertilization
1 Cortical reaction 2 Fusion 2.1 Cell membranes 2.2 Transformations 2.3 Replication 2.4 Mitosis 3 Fertilization age 4 Diseases 5 See also 6 References 7
External links Anatomy ( edit ) Corona radiata ( edit ) The sperm binds through the corona radiata , a layer of follicle cells on the outside of the secondary
oocyte . Fertilization occurs when the nucleus of both a sperm and an egg fuse to form a diploid cell , known as zygote . The successful fusion of gametes forms
a new organism . Cone of attraction and perivitelline membrane ( edit ) Where the spermatozoon is about to pierce , the yolk ( ooplasm ) is drawn out into a
conical elevation , termed the cone of attraction or reception cone . Once the spermatozoon has entered , the peripheral portion of the yolk changes into a
membrane , the perivitelline membrane , which prevents the passage of additional spermatozoa .
</item 14>

<item 15>
An ossification center is where cartilage begins transforming into bone: cartilage cells enlarge, matrix calcifies, and cells eventually atrophy. Primary
centers appear first—usually before birth, in long-bone shafts and the bodies of irregular bones; secondary centers generally appear later, often after birth,
in long-bone ends. Some irregular bones have multiple primary centers.

The glenoid cavity is a shallow, pear-shaped socket on the scapula that articulates with the humeral head to
</item 15>

<item 16>
Brain
At the next stage , the forebrain splits into two vesicles called the telencephalon ( which will contain the cerebral cortex , basal ganglia , and related
structures ) and the diencephalon ( which will contain the thalamus and hypothalamus ) . At about the same time , the hindbrain splits into the metencephalon (
which will contain the cerebellum and pons ) and the myelencephalon ( which will contain the medulla oblongata ) . Each of these areas contains proliferative
zones where neurons and glial cells are generated ; the resulting cells then migrate , sometimes for long distances , to their final positions . Once a neuron
is in place , it extends dendrites and an axon into the area around it . Axons , because they commonly extend a great distance from the cell body and need to
reach specific targets , grow in a particularly complex way . The tip of a growing axon consists of a blob of protoplasm called a growth cone , studded with
chemical receptors .
</item 16>

<item 17>
Gallbladder
Early in development , the human embryo has three germ layers and abuts an embryonic yolk sac . During the second week of embryogenesis , as the embryo grows ,
it begins to surround and envelop portions of this sac . The enveloped portions form the basis for the adult gastrointestinal tract . Sections of this foregut
begin to differentiate into the organs of the gastrointestinal tract , such as the esophagus , stomach , and intestines . During the fourth week of
embryological development , the stomach rotates . The stomach , originally lying in the midline of the embryo , rotates so that its body is on the left . This
rotation also affects the part of the gastrointestinal tube immediately below the stomach , which will go on to become the duodenum . By the end of the fourth
week , the developing duodenum begins to spout a small outpouching on its right side , the hepatic diverticulum , which will go on to become the biliary tree .
Just below this is a second outpouching , known as the cystic diverticulum , that will eventually develop into the gallbladder . Function ( edit ) 1 .
</item 17>

<item 18>
Brain
For example , primates have brains 5 to 10 times larger than the formula predicts . Predators tend to have larger brains than their prey , relative to body size
. The main subdivisions of the embryonic vertebrate brain , which later differentiate into the forebrain , midbrain and hindbrain . All vertebrate brains share
a common underlying form , which appears most clearly during early stages of embryonic development . In its earliest form , the brain appears as three swellings
at the front end of the neural tube ; these swellings eventually become the forebrain , midbrain , and hindbrain ( the prosencephalon , mesencephalon , and
rhombencephalon , respectively ) . At the earliest stages of brain development , the three areas are roughly equal in size . In many classes of vertebrates ,
such as fish and amphibians , the three parts remain similar in size in the adult , but in mammals the forebrain becomes much larger than the other parts , and
the midbrain becomes very small . The brains of vertebrates are made of very soft tissue . Living brain tissue is pinkish on the outside and mostly white on the
inside , with subtle variations in color .
</item 18>

<item 19>
Ossification center
Most bones have only one primary center ( e.g. all long bones ) but some irregular bones such as the os coxa ( hip ) and vertebrae have multiple primary centers
. A secondary ossification center is the area of ossification that appears after the primary ossification center has already appeared -- most of which appear
during the postnatal and adolescent years . Most bones have more than one secondary ossification center . In long bones , the secondary centres appear in the
epiphyses . References ( edit ) This article incorporates text in the public domain from the 20th edition of Gray 's Anatomy ( 1918 ) Jump up ^ Gray and Spitzka
( 1910 ) , page 44 . Bibliography ( edit ) Gray , Henry ; Spitzka , Edward Anthony ( 1910 ) . Anatomy , descriptive and applied . the University of California :
Lea & Febiger .
</item 19>

<item 20>
Crown-of-thorns starfish
Life - cycle ( edit ) Gametes and embryos ( edit ) Stained cross-section of ripe ovary full of ova Stained cross-section of testis ( sperm are blue ) Spawning
First cell divisions within fertilised eggs , ca . 0.3 mm diam Free - living gastrula stage , ca . 0.5 mm long Gonads increase in size as the animals become
sexually mature and at maturity fill the arms and extend into the disk region . The ripe ovaries and testes are readily distinguished with the former being more
yellow and having larger lobes . In section they are very different with the ovaries densely filled with nutrient - packed ova ( see ovum and photograph ) and
the testes densely filled with sperm , which consist of little more than a nucleus and flagellum .
</item 20>
=== END ITEM id=5428a70fad6a5a0c ===

=== ITEM id=47108fbd894e1305 ===
Gold sentences and facts:
Sentence 0: No . Title Original air date `` The Dark Dream Begins '' `` Kuroki Yume no Hajimari '' ( 黒き 夢 の はじまり ) August 28 , 2016 Elizabeth Liones goes to the Boar Hat , where all her friends are still asleep following the festival . After Elizabeth is greeted by Hawk outside , Meliodas introduces her to a meat pie made with vegetables that looks like Hawk , but it turns out to be unfit for human consumption . Meliodas has the idea of using pork as the main ingredient , which causes Hawk to make haste out of the bar . Meliodas comes up with a contest for his friends , in which he will obey any order for a day from whoever catches Hawk first . However , Hawk manages to outsmart them due to his small size . Hawk returns to the Boar Hat and eats food scraps made by Ban , who is declared the winner as a result . At night , Meliodas takes Elizabeth back to the palace while also assuring that his purpose in life is to protect her . Meliodas then goes to the catacombs to see the Horn of Cernunnos . When the goddess vessel taunts him for his reputation as a demon , Meliodas destroys the Horn of Cernunnos in retaliation . `` Our Fighting Festival '' `` Futari no Ken'ka Matsuri '' ( 二 人 の 喧嘩 祭り ) September 4 , 2016 Ban walks up to a mountaintop to finally settle matters with Meliodas , but the former is surprised to see Elizabeth and Hawk as well as the other members of the Seven Deadly Sins and the Holy Knights as part of an audience . Merlin casts a gigantic cubic barrier around Meliodas and Ban in order for the spectators to safely watch the fight . Meanwhile , King and Hauser have their own fight to win the attention of Diane . Ban initiates a brutal attack on Meliodas that somehow weakens most of the spectators . The fight ends in a stalemate after the two of them exchange rapid punches that cause the barrier to break . They remain friends and head back down to the Boar Hat for a drink . `` In Pursuit of First Love '' `` Hatsukoi o Oikakete '' ( 初恋 を 追いかけ て ) September 11 , 2016 King still hesitates to confess his feelings for Diane . Meanwhile , Diane leaves the Boar Hat and heads to a construction site in town , recalling the devastating collateral damage she caused due to her immense size . The construction workers there apologize to her and thank her for saving the kingdom . When King comes to see Diane , the two decide to play a game of tag across town . Outside a church , a wedding ceremony is interrupted by a demon , in which Diane and King combine their skills in defeating the demon . King asks Diane if she regained her memories , and she answers him with a kiss on his cheek . The moment is ruined when a brick suddenly falls on his head , and he later wakes up next to her , having forgotten what they did during the day . `` The Shape of Love '' `` Ai no Katachi '' ( 愛 の かたち ) September 18 , 2016 Merlin agrees to be a waitress at the Boar Hat , but first she wants Meliodas and Gowther to follow Gilthunder to find out if he is being stalked by someone . Meanwhile , Gilthunder , Hauser and Griamore are each hit with falling debris in the streets , unaware of the situation . Gowther is distracted by a boy named Pelliot , who asks him to retrieve a fat cat off a roof . Since Gowther reminds Pelliot of his mother , who recently passed away , Gowther transforms into Pelliot 's mother for a moment and disappears when Pelliot 's father finds Pelliot . Meliodas finds Gilthunder , Hauser and Griamore at a restaurant , where he purposely spills coffee to expose Vivian , revealed as the stalker . Merlin punishes Vivian by planting a cursed ring on her finger , which will bring pain to her each time the curse is activated , and Merlin explains that the Ten Commandments are the highest class in the demon race . At the Boar Hat , Merlin quits her job as a waitress , while Hawk and Gowther fill in for the position , much to the guys ' dismay .
  Fact 0.0: The episode 'The Dark Dream Begins' (Japanese title 'Kuroki Yume no Hajimari', 黒き 夢 の はじまり) first aired on August 28, 2016.
  Fact 0.1: Elizabeth Liones goes to the Boar Hat, where all her friends are still asleep following the festival.
  Fact 0.2: After Elizabeth is greeted by Hawk outside, Meliodas introduces her to a meat pie made with vegetables that looks like Hawk.
  Fact 0.3: The meat pie made with vegetables turns out to be unfit for human consumption.
  Fact 0.4: Meliodas has the idea of using pork as the main ingredient.
  Fact 0.5: Using pork as the main ingredient causes Hawk to make haste out of the bar.
  Fact 0.6: Meliodas comes up with a contest for his friends.
  Fact 0.7: In the contest, Meliodas will obey any order for a day from whoever catches Hawk first.
  Fact 0.8: Hawk manages to outsmart the contestants due to his small size.
  Fact 0.9: Hawk returns to the Boar Hat and eats food scraps made by Ban.
  Fact 0.10: Ban is declared the winner as a result.
  Fact 0.11: At night, Meliodas takes Elizabeth back to the palace.
  Fact 0.12: Meliodas assures Elizabeth that his purpose in life is to protect her.
  Fact 0.13: Meliodas then goes to the catacombs to see the Horn of Cernunnos.
  Fact 0.14: When the goddess vessel taunts Meliodas for his reputation as a demon, Meliodas destroys the Horn of Cernunnos in retaliation.
  Fact 0.15: The episode 'Our Fighting Festival' (Japanese title 'Futari no Ken'ka Matsuri', 二 人 の 喧嘩 祭り) first aired on September 4, 2016.
  Fact 0.16: Ban walks up to a mountaintop to finally settle matters with Meliodas.
  Fact 0.17: Ban is surprised to see Elizabeth and Hawk as well as the other members of the Seven Deadly Sins and the Holy Knights as part of an audience.
  Fact 0.18: Merlin casts a gigantic cubic barrier around Meliodas and Ban so the spectators can safely watch the fight.
  Fact 0.19: King and Hauser have their own fight to win the attention of Diane, meanwhile.
  Fact 0.20: Ban initiates a brutal attack on Meliodas that somehow weakens most of the spectators.
  Fact 0.21: The fight ends in a stalemate after the two of them exchange rapid punches that cause the barrier to break.
  Fact 0.22: Meliodas and Ban remain friends and head back down to the Boar Hat for a drink.
  Fact 0.23: The episode 'In Pursuit of First Love' (Japanese title 'Hatsukoi o Oikakete', 初恋 を 追いかけ て) first aired on September 11, 2016.
  Fact 0.24: King still hesitates to confess his feelings for Diane.
  Fact 0.25: Diane leaves the Boar Hat and heads to a construction site in town.
  Fact 0.26: Diane recalls the devastating collateral damage she caused due to her immense size.
  Fact 0.27: The construction workers at the site apologize to Diane and thank her for saving the kingdom.
  Fact 0.28: When King comes to see Diane, the two decide to play a game of tag across town.
  Fact 0.29: Outside a church, a wedding ceremony is interrupted by a demon.
  Fact 0.30: Diane and King combine their skills in defeating the demon.
  Fact 0.31: King asks Diane if she regained her memories, and she answers him with a kiss on his cheek.
  Fact 0.32: The moment is ruined when a brick suddenly falls on King's head.
  Fact 0.33: King later wakes up next to Diane, having forgotten what they did during the day.
  Fact 0.34: The episode 'The Shape of Love' (Japanese title 'Ai no Katachi', 愛 の かたち) first aired on September 18, 2016.
  Fact 0.35: Merlin agrees to be a waitress at the Boar Hat.
  Fact 0.36: Before taking the waitress job, Merlin wants Meliodas and Gowther to follow Gilthunder to find out if he is being stalked by someone.
  Fact 0.37: Gilthunder, Hauser and Griamore are each hit with falling debris in the streets, unaware of the situation.
  Fact 0.38: Gowther is distracted by a boy named Pelliot, who asks him to retrieve a fat cat off a roof.
  Fact 0.39: Gowther reminds Pelliot of his mother, who recently passed away.
  Fact 0.40: Gowther transforms into Pelliot's mother for a moment.
  Fact 0.41: Gowther disappears when Pelliot's father finds Pelliot.
  Fact 0.42: Meliodas finds Gilthunder, Hauser and Griamore at a restaurant.
  Fact 0.43: Meliodas purposely spills coffee to expose Vivian.
  Fact 0.44: Vivian is revealed as the stalker.
  Fact 0.45: Merlin punishes Vivian by planting a cursed ring on her finger.
  Fact 0.46: The cursed ring will bring pain to Vivian each time the curse is activated.
  Fact 0.47: Merlin explains that the Ten Commandments are the highest class in the demon race.
  Fact 0.48: At the Boar Hat, Merlin quits her job as a waitress.
  Fact 0.49: Hawk and Gowther fill in for the waitress position.
  Fact 0.50: Hawk and Gowther filling in for the waitress position is much to the guys' dismay.

Retrieved items:
<item 1>
List of The Seven Deadly Sins episodes
`` The Sword of the Holy Knight '' `` Seikishi no Ken '' ( 聖 騎士 の 剣 ) October 12 , 2014 Holy Knight Gilthunder plants his sword in the center of a town named
the Bernia Village , thus preventing the town from making the Bernia Ale , the primary source of income . After innumerable unsuccessful attempts by the
villagers to remove the sword , which blocked the water source , Meliodas easily removes the object . A celebration is held at the Boar Hat , and Meliodas is
hailed as a savior of the Bernia Village . Gilthunder , wanting to confirm whether the removal of his sword was an accident or not , throws a spear imbued with
his power towards the town . However , Meliodas easily stops and throws the spear back , destroying Fort Solgales . Meliodas , Elizabeth and Hawk decide to
proceed to the Forest of White Dreams .
</item 1>

<item 2>
List of The Seven Deadly Sins episodes
15 `` Unholy Knight '' `` Anhōryi Naito '' ( アンホーリィ ・ ナイト ) January 25 , 2015 Gowther gives the head of the Armor Giant to the members of Dawn Roar in order to
convince them to withdraw from battle . However , the demon breaks through the armor and attacks Meliodas , Ban , King and Gowther . Meliodas lowers his guard
upon noticing a Holy Knight merged into the demon 's chest , but Gowther uses his Sacred Treasure , the Twin Bow Herritt , to stop the demon . Meanwhile , Cain
visits Elizabeth in the Boar Hat , where he tells her the story of Liz , a knight from an enemy kingdom who became Meliodas 's past lover after he saved her
from being sentenced to death . Ban gouges out the heart of the Holy Knight , recognized as Guila 's father Dale , yet the demon still remains alive . Elizabeth
rushes to Meliodas and gives him Liz 's sword left behind , which allows him to destroy the demon . It is realized that Dale was one of Hendrickson 's failed
demon experiments .
</item 2>

<item 3>
List of The Seven Deadly Sins episodes
As they run away from Diane , involving a pair of shepherds along the way , Meliodas soon succumbs to hypnosis as well and fights Diane . Meanwhile , Ban strips
Jericho of her armor to wear for himself , but is subsequently stabbed in the chest by Jude . 6 `` The Poem of Beginnings '' `` Hajimari no Uta '' ( はじまり の 詩 )
November 9 , 2014 As Meliodas and Diane continue to fight each other under hypnosis , Friesia attacks the young shepherd with her insects . When Elizabeth risks
her life to protect the young shepherd , the latter is revealed to be Ruin . After Elizabeth manages to break off the bell from Ruin 's staff , Meliodas and
Diane regain their senses , soon defeating Ruin and Friesia , respectively . Meanwhile , Ban overpowers Jude and kills him , despite being pierced through the
chest . Meliodas , Elizabeth , Hawk and Diane make it to Baste Dungeon to rescue Sennett , but Meliodas and Ban cause the destruction of the structure during
their happy reunion .
</item 3>

<item 4>
List of The Seven Deadly Sins episodes
Vivian tries to trap Meliodas , Gilthunder , Margaret and Arthur in illusionary places , but Merlin , the Boar 's Sin of Gluttony , makes her first appearance
and breaks the spell . 21 `` The Looming Threat '' `` Ima , Soko ni Semaru Kyōi '' ( 今 、 そこ に せまる 脅威 ) March 8 , 2015 Hawk finds Ban in the catacombs underneath
the kingdom , where Ban makes contact with a goddess vessel through the Horn of Cernunnos . Ban is granted the request of resurrecting Elaine , but only with
the condition that he kills Meliodas . Meanwhile , Meliodas , Merlin , Gilthunder , Margaret and Arthur enter the chamber where Elizabeth and Bartra are being
held captive . Merlin takes Arthur and Bartra to Camelot to safety , but Hendrickson soon causes an explosion in the chamber , showing himself embedded in
darkness and causing terror in the town with the experimented Holy Knights turned into demons .
</item 4>

<item 5>
List of The Seven Deadly Sins episodes
`` Revival of the Demon Clan '' `` Majin - zoku Fukkatsu '' ( 魔神 族 復活 ) January 13 , 2018 After the defeat of demonized Hendrickson , The Seven Deadly Sins are
commended for their bravery and courage by King Bartra . However , just before the ceremony , Ban and King left the group . Earlier , Ban tells Meliodas that he
will leave the group . As Ban leaves the Boar Hat Bar , King sees him and asks where he is going . Ban tells King that he wants to go to the Fairy King Forest .
King then accompanies Ban on their journey . Meanwhile , it reveals that Hendricksen has survived that assault from the Sins and he is shocked upon seeing
Dreyfus alive . Dreyfus then summons the Commandments , ten demonized warriors with the intent of destroying the Sins .
</item 5>

<item 6>
List of The Seven Deadly Sins episodes
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 6>

<item 7>
List of The Seven Deadly Sins episodes
The six of them regroup back at Dalmary Town , where Dana , revealed to still be alive , treats them to a meal as a courtesy . Meanwhile , King , the Grizzly 's
Sin of Sloth , is shown to be allied with Gilthunder . 7 `` A Touching Reunion '' `` Kandō no Saikai '' ( 感動 の 再会 ) November 16 , 2014 During a flashback , Ban
seeks for the Fountain of Youth deep inside the Fairy King 's Forest , but he is repeatedly thwarted by Elaine , Holy Maiden of the Fountain of Youth . However
, Elaine realizes that Ban is different from other humans . Ban wants the Fountain of Youth in hopes of gaining something good in his life . In the present ,
Meliodas , Elizabeth , Hawk , Diane and Ban make plans to go to the Capital of the Dead . Ban wanders off in a nearby village and encounters King , in which the
former does not recognize the latter at first . The two start fighting until the others find Ban , causing King to fly away in silence .
</item 7>

<item 8>
List of The Seven Deadly Sins episodes
It is realized that Dale was one of Hendrickson 's failed demon experiments . 16 `` The Legends , Provoked '' `` Karitaterareru Densetsu - tachi '' ( 駆り立て られる
伝説 たち ) February 1 , 2015 Gowther is welcomed by the others into their group , but he soon finds out the true secrets behind them by delving deep into their
memories and emotions . Meanwhile , Hendrickson and Helbram have the hilt of Meliodas 's sword in possession , in which they plan to use it as a fragment of a
ritual relic , known as the Coffin of Eternal Darkness , to resurrect the red demon race as a means to start a holy war . At the Boar Hat , Holy Knight Vivian
suddenly appears and kidnaps Elizabeth and Hawk . Diane throws Meliodas , Ban and Gowther toward the Kingdom of Liones , where the three are bombarded by an
army of Holy Knights on the north side of the castle .
</item 8>

<item 9>
List of The Seven Deadly Sins episodes
However , Arthur Pendragon , the young king of Camelot , has approached the south side of the castle with his own army . 17 `` The First Sacrifice '' `` Saisho
no Gisei '' ( 最初 の 犠牲 ) February 8 , 2015 Hendrickson tries to convince Arthur to leave the castle , but to no avail . Instead , Hendrickson escorts Arthur
inside the castle and suddenly engages him in battle . Meanwhile , Elizabeth and Hawk are teleported inside the dungeon of the castle , and they try to find a
way out . Meliodas , Ban and Gowther manage to defeat the army and sneak inside a town of the kingdom , while King summons his black hound Oslow to use its
mouth to teleport Diane inside the castle . However , Diane is attacked by Guila , Jericho , Gilthunder , Hauser , Helbram and Great Holy Knight Dreyfus . Diane
tries to defend herself , but Dreyfus overpowers her with an attack that sends her crashing onto the town streets .
</item 9>

<item 10>
List of The Seven Deadly Sins episodes
The round of the finals is Diane versus Meliodas , while Guila and Jericho are making their way towards Vaizel . 12 `` Bloodcurdling Cannon '' `` Senritsu no
Kanon '' ( 戦慄 の カノン ) December 21 , 2014 Guila and Jericho interrupt the tournament and cause terror upon the merchant town . King subdues Guila and Jericho
after Meliodas and Ban are defeated by them , but King is later overwhelmed by Holy Knight Helbram , who was disguised as tournament referee Love Helm .
Meanwhile , Elizabeth returns to her normal size and stumbles upon her elder sister Veronica Liones , who scolds Elizabeth for being involved with Meliodas .
Veronica then traps Meliodas inside Goddess Amber , a stone specifically made to seal demonic beings . Elizabeth runs away with Meliodas 's sword and Goddess
Amber , while Griamore temporarily restrains Guila and Jericho . Veronica catches up to Elizabeth and shields her from an explosion made by Guila , which causes
Veronica to pass away .
</item 10>

<item 11>
List of The Seven Deadly Sins episodes
Meanwhile , Great Holy Knight Hendrickson summons Jericho and Twigo underground , offering them blood from the corpse of a red demon as a means of enhancing
their strength . Twigo explodes after drinking the blood , but Jericho manages to survive the excruciating experience . 10 `` The Vaizel Fighting Festival '' ``
Baizeru Kenka Matsuri '' ( バイゼル 喧嘩 祭り ) December 7 , 2014 The fighting festival starts with an elimination round that results in eight contestants left standing
. The first round of the quarterfinals is Holy Knight Griamore versus `` Matrona '' , in which Matrona manages to break Griamore 's barrier and send him flying
. Matrona is revealed to be a shrunken Diane wearing Elizabeth 's clothing . Diane and Elizabeth previously encountered a giant mushroom called a Chicken -
Matango that shrunk them both when it felt threatened . The second round is Holy Knight Hauser versus three - time champion Taizoo , in which the former defeats
the latter with one punch .
</item 11>

<item 12>
List of The Seven Deadly Sins episodes
Meanwhile , King and Hauser have their own fight to win the attention of Diane . Ban initiates a brutal attack on Meliodas that somehow weakens most of the
spectators . The fight ends in a stalemate after the two of them exchange rapid punches that cause the barrier to break . They remain friends and head back down
to the Boar Hat for a drink . `` In Pursuit of First Love '' `` Hatsukoi o Oikakete '' ( 初恋 を 追いかけ て ) September 11 , 2016 King still hesitates to confess his
feelings for Diane . Meanwhile , Diane leaves the Boar Hat and heads to a construction site in town , recalling the devastating collateral damage she caused due
to her immense size . The construction workers there apologize to her and thank her for saving the kingdom . When King comes to see Diane , the two decide to
play a game of tag across town . Outside a church , a wedding ceremony is interrupted by a demon , in which Diane and King combine their skills in defeating the
demon . King asks Diane if she regained her memories , and she answers him with a kiss on his cheek .
</item 12>

<item 13>
List of The Seven Deadly Sins episodes
When Elizabeth calls out for Meliodas , he emerges from within Goddess Amber with a darker side to him . 13 `` The Angel of Destruction '' `` Hakai no Shito ''
( 破壊 の 使徒 ) January 11 , 2015 With his true power finally shown , Meliodas clashes with Helbram , who takes note on how Meliodas hones his dark abilities .
After managing to defeat Meliodas , Helbram steals Meliodas 's sword . Ban takes Elizabeth , Hawk and King to safety , while Diane returns to her normal size
and wields Gideon with attacks that crumble the earth , forcing Helbram to retreat with Guila and Jericho in tow . Elizabeth embraces Meliodas after he is
rescued by Diane , later lamenting the death of Veronica . Ban and King express their motives behind taking back the kingdom . With his sword now stolen ,
Meliodas vows to end the ongoing war once and for all .
</item 13>

<item 14>
List of The Seven Deadly Sins episodes
The two start fighting until the others find Ban , causing King to fly away in silence . As Meliodas , Elizabeth , Hawk , Diane and Ban later set off to the
Capital of the Dead , they go to a field of flowers , which sends them to their destination . However , King follows them there and chases Ban , who sees a
glimpse of Elaine from a distance . 8 `` The Fearsome Pursuer '' `` Osorubeki Tsuisekisha '' ( 恐る べき 追跡 者 ) November 23 , 2014 King petrifies Ban after
revealing that Elaine is actually his sister . During another flashback , Ban tries to protect Elaine while confronting a red demon that is destroying the Fairy
King 's Forest . However , after Elaine gets hurt , she sacrifices her life by ingesting the Fountain of Youth into Ban to allow him to defeat the red demon .
In the present , Holy Knight Guila enters the Capital of the Dead and battles Meliodas and Diane , while Elizabeth and Hawk run away to safety . Elaine , first
unseen to King , releases Ban from petrification with a kiss .
</item 14>

<item 15>
List of The Seven Deadly Sins episodes
Meanwhile , Ban escapes from his cell , but Jericho fails to subdue him . `` Even If You Should Die '' `` Tatoe Anata ga Shindemo '' ( たとえ あなた が 死ん でも )
November 2 , 2014 As Golgius attempts to take Meliodas 's sword , Meliodas awakens with no sign of being poisoned , proceeding to blast an aura that causes
Golgius to flee . Meliodas , Elizabeth and Hawk find Golgius , who stabs Dana through the back and then attacks the three using his power of invisibility . Once
Meliodas forces Golgius to retreat by horse , Meliodas later consoles Elizabeth after she blames herself for the death of Dana , whose daughter Sennett is
imprisoned inside Baste Dungeon . When Meliodas , Elizabeth and Hawk set off to Baste Dungeon , they encounter Diane , who suddenly attacks them after
succumbing to hypnosis by Ruin at the sound of his bell .
</item 15>

<item 16>
List of The Seven Deadly Sins episodes
Things return to normal inside the kingdom , and a festival is held at night . The next day , Elizabeth joins Meliodas , Hawk , Diane , Ban , King , Gowther and
Merlin in finding the last member of the Seven Deadly Sins , Escanor , the Lion 's Sin of Pride . The Seven Deadly Sins : signs of Holy war ( edit ) No . Title
Original air date `` The Dark Dream Begins '' `` Kuroki Yume no Hajimari '' ( 黒き 夢 の はじまり ) August 28 , 2016 Elizabeth Liones goes to the Boar Hat , where all
her friends are still asleep following the festival . After Elizabeth is greeted by Hawk outside , Meliodas introduces her to a meat pie made with vegetables
that looks like Hawk , but it turns out to be unfit for human consumption . Meliodas has the idea of using pork as the main ingredient , which causes Hawk to
make haste out of the bar . Meliodas comes up with a contest for his friends , in which he will obey any order for a day from whoever catches Hawk first .
</item 16>

<item 17>
List of The Seven Deadly Sins episodes
14 `` A Reader of Books '' `` Hon o Yomu Hito '' ( 本 を 読む ひと ) January 18 , 2015 News about several sightings of an Armor Giant somewhere in Ordan Forest
reaches Helbram , who quickly sends Dawn Roar , an elite group of Holy Knights , to search for the Armor Giant . Meanwhile , Guila visits her younger brother
Zeal , and she later kills three thugs who bullied him for his spare change . Meliodas and his friends split up in the nearby village . Elizabeth and Hawk
encounter a boy named Alan , who is looking for some glue to repair armor . Upon hearing the low growls that echo in the forest , Meliodas , Ban and King find
the Armor Giant being surrounded by Dawn Roar , but Meliodas , Ban and King are no match against Dawn Roar . Just as it seems that the Armor Giant is about to
be slain , Alan intercepts and reveals himself as Gowther , the Goat 's Sin of Lust .
</item 17>

<item 18>
List of The Seven Deadly Sins episodes
Elaine , first unseen to King , releases Ban from petrification with a kiss . Ban joins Meliodas and Diane in the battle against Guila , while Elaine tells King
to understand Ban and save him . After being informed by Elizabeth and Hawk about the battle that is going on , King executes a surprise attack from behind
through Ban to strike Guila . 9 `` Dark Pulse '' `` Ankoku no Myakudō '' ( 暗黒 の 脈動 ) November 30 , 2014 King overpowers and single - handedly defeats Guila
using his Sacred Treasure , the Spirit Spear Chastiefol . As Meliodas , Elizabeth , Hawk , Diane , Ban and King return to the village , King tells the others
that his Sacred Treasure unlocks his full potential in combat . However , Meliodas sold his , Diane lost hers and Ban got his stolen . Meliodas , Ban and King
head to the Merchant Town Vaizel during the annual fighting festival , in which the grand prize happens to be Diane 's Sacred Treasure , the War Hammer Gideon .
</item 18>

<item 19>
List of The Seven Deadly Sins episodes
However , Hawk manages to outsmart them due to his small size . Hawk returns to the Boar Hat and eats food scraps made by Ban , who is declared the winner as a
result . At night , Meliodas takes Elizabeth back to the palace while also assuring that his purpose in life is to protect her . Meliodas then goes to the
catacombs to see the Horn of Cernunnos . When the goddess vessel taunts him for his reputation as a demon , Meliodas destroys the Horn of Cernunnos in
retaliation . `` Our Fighting Festival '' `` Futari no Ken'ka Matsuri '' ( 二 人 の 喧嘩 祭り ) September 4 , 2016 Ban walks up to a mountaintop to finally settle
matters with Meliodas , but the former is surprised to see Elizabeth and Hawk as well as the other members of the Seven Deadly Sins and the Holy Knights as part
of an audience . Merlin casts a gigantic cubic barrier around Meliodas and Ban in order for the spectators to safely watch the fight .
</item 19>

<item 20>
List of The Seven Deadly Sins episodes
In the present , King manages to defeat Helbram , who is finally able to rest in peace and atone for his grudge against humans . Meanwhile , after Arthur is
overwhelmed by Hendrickson , Meliodas jumps in the scene . 20 `` The Courage Charm '' `` Yūki no Majinai '' ( 勇気 の まじない ) March 1 , 2015 Gilthunder leaves
Dreyfus to fight Meliodas alone , while Hendrickson deals with Arthur and ultimately defeats him . Meanwhile , Elizabeth wakes up in a chamber and finds her
father , King Bartra Liones . Meliodas then finds himself outmatched against Gilthunder , Hendrickson and Vivian . At the same time , Margaret decides to take
her own life by jumping off a castle tower . Margaret and Gilthunder are both released from their curse in the form of monsters , thanks to Meliodas . While
Margaret is thus saved from falling , Hendrickson tries to finish Meliodas off , but Gilthunder stands in the way and knocks down Hendrickson at full force .
</item 20>
=== END ITEM id=47108fbd894e1305 ===

=== ITEM id=d6ce86a0103e426d ===
Gold sentences and facts:
Sentence 0:  He creates bespoke millinery under the J Smith Esquire brand for a portfolio of private clients that includes Angelina Jolie, Brad Pitt and Amal Clooney.
  Fact 0.0: This person creates bespoke millinery under the J Smith Esquire brand.
  Fact 0.1: This person creates bespoke millinery for a portfolio of private clients.
  Fact 0.2: The portfolio of private clients includes Angelina Jolie.
  Fact 0.3: The portfolio of private clients includes Brad Pitt.
  Fact 0.4: The portfolio of private clients includes Amal Clooney.
Sentence 1: Amal Clooney ("née" Alamuddin, Arabic: أمل علم الدين‎ ‎ ; born 3 February 1978) is a barrister at Doughty Street Chambers, specialising in international law and human rights.
  Fact 1.0: Amal Clooney is also known by the name Alamuddin (née Alamuddin).
  Fact 1.1: Amal Clooney's Arabic name is أمل علم الدين.
  Fact 1.2: Amal Clooney was born on 3 February 1978.
  Fact 1.3: Amal Clooney is a barrister at Doughty Street Chambers.
  Fact 1.4: Amal Clooney specialises in international law.
  Fact 1.5: Amal Clooney specialises in human rights.

Retrieved items:
<item 1>
David Finnegan
David Ignatius Finnegan (January 28, 1941 – October 12, 2015) was an American attorney, talk show host, and politician.

 He was a partner at Finnegan, Underwood, Ryan & Tierney.
</item 1>

<item 2>
The entries cover British and Irish figures, families, and titles: Edmund Bartley-Denniss, barrister, Conservative MP, Freemason, and cycling pioneer; several
Mortimers and their royal claims, marriages, and fortunes; the 1405 Tripartite Indenture dividing England and Wales; and Lady Elizabeth Percy. They also trace
Richard Sherman and Miles Barne’s parliamentary careers, peerages including Plunket, Norbury, Cardross, Cowper, and Galway, North
</item 2>

<item 3>
Pupil master
Occasionally, a pupil barrister may undertake a third "six", extending the training period a further six months.

 At the end of pupillage, to continue practising the law, a barrister may attempt to become a tenant in a set of barristers' chambers, or find a position as an
employed barrister.
</item 3>

<item 4>
City Cruises runs year-round, wheelchair-accessible Thames sightseeing services between major London piers, plus private charters, the London Showboat dinner
cruise and permanently moored Hispaniola restaurant. The remaining entries describe London locations and institutions: Doughty Street Chambers’ legal work and
Doughty Street’s history; Westminster’s landmarks and former parishes; Abbey Road and its Beatles association; Westminster Underground station; Temple Bar’s
ceremonial role and Wren gateway; and the former Westminster Magistrates’
</item 4>

<item 5>
Pamela Gilbert: consumer-rights lawyer/lobbyist; Nuria Oliver: leading Spanish computer scientist; Aloha Dalire: first Miss Aloha Hula; Yannis Pappas: comedian,
former social worker; Li Sizhong: influential Chinese ichthyologist; Mike Long: technology-company CEO; Marjorie Scardino: first woman to lead a FTSE 100 firm;
Richard Yoo: Rackspace co-founder; Robin Chase: Zipcar co-founder;
</item 5>

<item 6>
Baron Plunket
Baron Plunket, of Newtown in the County of Cork, is a title in the Peerage of the United Kingdom.

 It was created in 1827 for the prominent Irish lawyer and Whig politician William Plunket.

 He served as Lord Chancellor of Ireland from 1830 and 1834 and again from 1835 to 1841.

 His eldest son, the second Baron, was Bishop of Tuam, Killala and Achonry between 1839 and 1866.

 He was succeeded by his younger brother, the third Baron.

 He was a barrister.

 His eldest son, the fourth Baron, served as Archbishop of Dublin between 1884 and 1897.

 He was succeeded by his eldest son, the fifth Baron.

 He was a diplomat and held office as Governor of New Zealand between 1904 and 1910.

 His grandson, Patrick, the seventh Baron, was Equerry to both King George VI and Queen Elizabeth II.

 He was succeeded by his younger brother, Robin who died in 2013 and was in turn succeeded by his nephew, Tyrone who was a Page of Honour to Queen Elizabeth II.
</item 6>

<item 7>
Guglielmo Verdirame
Guglielmo Verdirame (born in Reggio di Calabria, Italy) is a Professor of International Law at King's College London in the Department of War Studies and the
School of Law.

 He was previously a university lecturer in law at the University of Cambridge, Faculty of Law, and a Fellow of the Lauterpacht Centre for International Law.

 He practises as a barrister at 20 Essex Street Chambers.
</item 7>

<item 8>
Mónica Feria Tinta
Mónica Feria Tinta is a leading public international lawyer.

 She practises as a Barrister at 20 Essex Street Chambers.

 In 2000 she became the first Peruvian-born lawyer to receive the Diploma of the Hague Academy of International Law in history.

 Her litigation work led to the first international human rights court decision ordering the prosecution of a former Head of State for crimes under
international law.

 She was awarded the Inge Genefke International Award for her work as an international lawyer in 2006 and was co-recipient of the Gruber Justice Prize 2007, for
her contributions advancing the cause of justice as delivered through the legal system.

 She is a member of the Bar of England and Wales, and the American Society of International Law.
</item 8>

<item 9>
Barbados Bar Association
The Barbados Bar Association is a voluntary association of attorneys in Barbados who practise at the independent bar as barristers and Queen's Counsel.

 It was created by the Barbados Bar Association Act of 1940.
</item 9>

<item 10>
Amal Clooney
Amal Clooney ("née" Alamuddin, Arabic: أمل علم الدين‎ ‎ ; born 3 February 1978) is a barrister at Doughty Street Chambers, specialising in international law and
human rights.

 Her clients include Julian Assange, the founder of WikiLeaks, in his fight against extradition.

 She has also represented the former prime minister of Ukraine, Yulia Tymoshenko, and Egyptian-Canadian journalist Mohamed Fahmy.

 She is married to the American actor George Clooney.
</item 10>

<item 11>
Katherine Dienes
Katherine Dienes (born 1970) is a New Zealand-born organist, conductor and composer.

 She is currently Organist and Master of the Choristers at Guildford Cathedral and is the first woman to hold the most senior musical post in a Church of
England cathedral.

 Her husband is Patrick Williams - librarian of the Royal Phillharmonic Orchestra, and they have a daughter, Hannah, who is currently a chorister at Guildford
Cathedral
</item 11>

<item 12>
The entries profile actors and television productions. Tommy Knight is known for The Sarah Jane Adventures and Doctor Who; Mark Benton played Daniel Chalk in
Waterloo Road; Robin Chalk appeared in Dirty Dancing and Moon. Tamzin Outhwaite starred in EastEnders, Red Cap, Paradox, Vital Signs and Inside No. 9’s “Empty
Orchestra.” Dominic West is known for The Wire and Appropriate Adult; John Altman played Nick Cotton in EastEnders. Other entries cover children’s
</item 12>

<item 13>
Edward Fitzgerald (barrister)
Edward Hamilton Fitzgerald CBE QC is an English barrister who specialises in criminal law, public law, and international human rights law.

 His work against the death penalty has led him to represent despised criminals such as: Myra Hindley, a perpetrator in the Moors murders; Mary Bell, a child
killer; Maxine Carr; Jon Venables, one of James Bulger's killers; various IRA prisoners; and Abu Hamza, the controversial Muslim cleric.

 Fitzgerald is currently the joint head of Doughty Street Chambers along with Geoffrey Robertson QC.

 Fitzgerald has been called to the Bar in a number of jurisdictions including Belize, Grenada and St Vincent, and has been granted rights of audience to appear
in cases in Hong Kong, Trinidad and Tobago, St Lucia, Bahamas, and the British Virgin Islands.

 He is also a trustee and patron of a number of charities including The Death Penalty Project and The Longford Trust.
</item 13>

<item 14>
Edmund Bartley-Denniss
Sir Edmund Robert Bartley Bartley-Denniss KC (9 April 1854 – 20 March 1931), born Edmund Robert Bartley Denniss, was a barrister, prominent Freemason and
Conservative Party Member of Parliament in the United Kingdom.

 He was also a pioneer of the sport of cycling in Britain.
</item 14>

<item 15>
18 Doughty Street
18 Doughty Street was a British political Internet-based broadcaster that hosted a webcast as its chief product.

 It began broadcasting at 18:55 on 10 October 2006, from its studio at 18 Doughty Street in the Bloomsbury area of London, and ceased broadcasting at 23:00 on
Thursday 8 November 2007.

 It claimed to be Britain's first Internet-based TV station.
</item 15>

<item 16>
Doughty Street
Doughty Street is a broad tree lined street in the Holborn district of the London Borough of Camden.

 The southern part is a continuation of the short John Street, which comes off Theobald's Road.

 The northern part crosses Guilford Street and ends at Mecklenburgh Square.

 The street is named after a landlord of the area at the time it was built, Henry Doughty.
</item 16>

<item 17>
Pamela Gilbert
Pamela B. Gilbert (born October 3, 1958) is an American lawyer and has been a partner of the law firm Cuneo Gilbert & LaDuca, LLP since 2003, where she heads
the firm's lobbying practice.

 Gilbert is a noted consumer rights advocate who has testified before Congress over fifty times and made dozens of appearances in the national print and
electronic media.
</item 17>

<item 18>
Doughty Street Chambers
Doughty Street Chambers is a British set of barristers' chambers situated in Bristol, Manchester and London's Doughty Street, undertaking criminal justice,
public law, immigration, employment, human rights and civil liberties work.
</item 18>

<item 19>
Shahram Taghavi
Shahram Taghavi is a barrister practising in the United Kingdom.

 He is a specialist in Judicial Review, Human Rights, Immigration and EU law.

 He was called to the England & Wales bar in 1994.

 He is a partner at Article 1, a law firm specialising in immigration, EU freedoms of movement and human rights law.

 He practised as an independent barrister at Doughty Street Chambers specialising in immigration and public law.

 He was head of both the Immigration and Public Law departments at Simons Muirhead & Burton solicitors.

 He was a Senior Barrister at Bates Wells & Braithwaite LLP as a member of their Public & Regulatory and Immigration departments, Deputy Head of Immigration at
Lewis Silkin LLP, Head of Immigration at Charles Russell LLP (now Charles Russell Speechly LLP) and National Head of Immigration at Grant Thornton LLP.
</item 19>

<item 20>
Pupil master
A pupil master ('pupilmaster' or 'pupil-master') or in the case of a female barrister, 'pupil mistress' etc., is the former name given to an experienced
barrister who a pupil shadows during their pupillage.

 The term pupil master or mistress has now been replaced by the term 'pupil supervisor'.

 Barristers are called to the Bar via one of the four Inns of Court upon successful completion of the BPTC and having undertaken a required number of
"qualifying sessions" in their chosen Inn of Court.

 In most cases, the newly called barrister is then required to undertake training for a period of at least a year before the barrister can start their own
private practice.

 This training period is known as pupillage, usually split into two periods of six months known as "sixes".

 The first "six" is a non-practising six, during which the pupil will shadow their pupil master; the second is usually a practising "six", when the pupil, with
their pupil master's permission, can undertake the supply of legal services and exercise rights of audience in court.
</item 20>
=== END ITEM id=d6ce86a0103e426d ===
