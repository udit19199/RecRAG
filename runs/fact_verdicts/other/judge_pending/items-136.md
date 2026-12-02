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

=== ITEM id=375fbf4359d8042f ===
Gold sentences and facts:
Sentence 0: 1924 Winter Olympics medal table Rank NOC Gold Silver Bronze Total Norway ( NOR ) 7 6 17 Finland ( FIN ) 11 Austria ( AUT ) 0 Switzerland ( SUI ) 0 United States ( USA ) 6 Great Britain ( GBR ) 7 Sweden ( SWE ) 0 8 Canada ( CAN ) 0 0 9 France ( FRA ) * 0 0 10 Belgium ( BEL ) 0 0 Total ( 10 NOCs ) 16 16 17 49
  Fact 0.0: The 1924 Winter Olympics medal table has the columns Rank, NOC, Gold, Silver, Bronze, and Total.
  Fact 0.1: The medal table lists Norway (NOR) with the values 7, 6, and 17.
  Fact 0.2: The medal table lists Finland (FIN) with the value 11.
  Fact 0.3: The medal table lists Austria (AUT) with the value 0.
  Fact 0.4: The medal table lists Switzerland (SUI) with the value 0.
  Fact 0.5: The medal table lists United States (USA) with the value 6.
  Fact 0.6: The medal table lists Great Britain (GBR) with the value 7.
  Fact 0.7: The medal table lists Sweden (SWE) with the values 0 and 8.
  Fact 0.8: The medal table lists Canada (CAN) with the values 0, 0, and 9.
  Fact 0.9: The medal table lists France (FRA), marked with an asterisk, with the values 0, 0, and 10.
  Fact 0.10: The medal table lists Belgium (BEL) with the values 0 and 0.
  Fact 0.11: The medal table's total row for the 10 NOCs lists the values 16, 16, 17, and 49.
Sentence 1: The 1924 Winter Olympics , officially known as the I Olympic Winter Games , and known at the time as Semaine Internationale des Sports d'Hiver ( `` International Winter Sports Week '' ) , was a winter multi-sport event held in Chamonix , France , from 25 January to 5 February 1924 . Norway topped the table , collecting seventeen medals in total , including four gold , three of which were won by Thorleif Haug in the nordic combined and cross-country skiing events . Norway also achieved two podium sweeps , winning all three medals in both the 50 km cross-country skiing and the nordic combined . This remained a record at the Winter Olympics until 2014 .
  Fact 1.0: The 1924 Winter Olympics was officially known as the I Olympic Winter Games.
  Fact 1.1: At the time, the 1924 Winter Olympics was known as Semaine Internationale des Sports d'Hiver ("International Winter Sports Week").
  Fact 1.2: The 1924 Winter Olympics was a winter multi-sport event.
  Fact 1.3: The 1924 Winter Olympics was held in Chamonix, France.
  Fact 1.4: The 1924 Winter Olympics was held from 25 January to 5 February 1924.
  Fact 1.5: Norway topped the medal table of the 1924 Winter Olympics.
  Fact 1.6: Norway collected seventeen medals in total at the 1924 Winter Olympics.
  Fact 1.7: Norway collected four gold medals at the 1924 Winter Olympics.
  Fact 1.8: Three of Norway's four gold medals at the 1924 Winter Olympics were won by Thorleif Haug.
  Fact 1.9: Thorleif Haug won his gold medals in the nordic combined and cross-country skiing events.
  Fact 1.10: Norway achieved two podium sweeps at the 1924 Winter Olympics.
  Fact 1.11: Norway won all three medals in the 50 km cross-country skiing event at the 1924 Winter Olympics.
  Fact 1.12: Norway won all three medals in the nordic combined event at the 1924 Winter Olympics.
  Fact 1.13: Norway's two podium sweeps at the 1924 Winter Olympics remained a record at the Winter Olympics until 2014.

Retrieved items:
<item 1>
1924 Winter Olympics medal table
International Olympic Committee . Archived from the original on 4 December 2008 . Retrieved 22 October 2017 . ( hide ) Olympic Games medal tables Olympic medal
All - time Olympic Games medal table Pierre de Coubertin medal Intercalated Games ( 1906 ) Summer Olympic Games 1896 1900 1904 1908 1912 1920 1924 1928 1932
1936 1948 1952 1956 1960 1964 1968 1972 1976 1980 1984 1988 1992 2000 2008 2012 2016 Winter Olympic Games 1924 1928 1932 1936 1948 1952 1956 1960 1964 1968 1972
1976 1980 1984 1988 1992 1998 2002 2006 2014 2018 Lists of Olympic medalists List of stripped Olympic medals List of Olympic medals by host nation List of ties
for medals at the Olympics Retrieved from `` https://en.wikipedia.
</item 1>

<item 2>
1924 Winter Olympics medal table
1924 Winter Olympics medal table - wikipedia 1924 Winter Olympics medal table Jump to : navigation , search Publicity poster for the event The 1924 Winter
Olympics , officially known as the I Olympic Winter Games , and known at the time as Semaine Internationale des Sports d'Hiver ( `` International Winter Sports
Week '' ) , was a winter multi-sport event held in Chamonix , France , from 25 January to 5 February 1924 . Norway topped the table , collecting seventeen
medals in total , including four gold , three of which were won by Thorleif Haug in the nordic combined and cross-country skiing events . Norway also achieved
two podium sweeps , winning all three medals in both the 50 km cross-country skiing and the nordic combined . This remained a record at the Winter Olympics
until 2014 . When it was held , the games were not formally recognised as being the Olympics , but acknowledged that they were held under the `` high patronage
of the International Olympic Committee '' . Partly due to this , varying figures are reported for the number of participants .
</item 2>

<item 3>
1924 Winter Olympics medal table
wikipedia.org/w/index.php?title=1924_Winter_Olympics_medal_table&oldid=824811466 '' Categories : 1924 Winter Olympics Winter Olympics medal tables Hidden
categories : CS1 French - language sources ( fr ) CS1 Norwegian - language sources ( no ) Use dmy dates from October 2017 Use British English from October 2017
Featured lists Talk Contents About Wikipedia Беларуская Български Català Čeština Deutsch Español Esperanto فارسی Français 한국어 हिन्दी Magyar Македонски
Nederlands 日本 語 Polski Português Русский Slovenščina Suomi Svenska ไทย Türkçe Українська اردو 中文 17 more Edit links This page was last edited on 9 February 2018
, at 17 : 05 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to
the Terms of Use and Privacy Policy .
</item 3>

<item 4>
Figure skating at the 2018 Winter Olympics – Ladies' singles
24 quotas were handed out during the 2017 World Figure Skating Championships and the remaining six were given out at the 2017 CS Nebelhorn Trophy . Each country
decided the entry of its teams , and athletes winning the quota were not necessarily granted the right to compete . All athletes competing must have met the
minimum total elements score , which does not include component scores . For the short program this was 20.00 and the free skate 36.00 . Schedule ( edit ) All
times are ( UTC + 9 ) . Date Time Round 21 February 10 : 00 Short program 23 February 10 : 00 Free skating Results ( edit ) Short program ( edit ) The short
program was held on 21 February . Pl . Name Nation TSS TES PCS SS TR PE CH IN Ded StN Alina Zagitova Olympic Athletes from Russia 82.92 WR 45.30 37.62 9.36 9.18
9.64 9.43 9.43 0.00 28 Evgenia Medvedeva Olympic Athletes from Russia 81.61 43.
</item 4>

<item 5>
1924 Winter Olympics medal table
Sports Reference . Archived from the original on 25 August 2017 . Retrieved 25 August 2017 . Jump up ^ Mallon , Bill ; Heijmans , Jereon ( 2011 ) . Historical
Dictionary of the Olympic Movement . Plymouth , UK : Scarecrow Press . p. 46 . ISBN 978 - 0 - 8108 - 7522 - 7 . Archived from the original on 14 October 2017 .
Jump up ^ `` Official Report of the 1924 Olympic Games ( PDF ) ( in French ) . International Olympic Committee . 1924 . p. 662 . Archived ( PDF ) from the
original on 26 February 2016 . Jump up ^ Jorsett , Per ( 13 February 2009 ) . `` Thorleif Haug '' . Norsk biografisk leksikon ( in Norwegian ) . Oslo :
Kunnskapsforlaget . Archived from the original on 21 September 2017 . Retrieved 20 September 2017 .
</item 5>

<item 6>
The 1924 Winter Olympics were held in Chamonix, France, from 25 January to 5 February. Norway led the medal table with 17 medals (4 gold), including three golds
for Thorleif Haug, and swept the podium in both the 50 km cross-country skiing and Nordic combined. Finland placed second with 11 medals; Clas Thunberg won five
in speed skating. Ten nations earned medals, for a total of 49. A 1974
</item 6>

<item 7>
1924 Winter Olympics medal table
References ( edit ) ^ Jump up to : `` 1924 Medal Tally '' . Topend Sports . Archived from the original on 25 August 2017 . Retrieved 25 August 2017 . ^ Jump up
to : `` Chamonix 1924 '' . International Olympic Committee . Archived from the original on 1 September 2017 . Retrieved 24 August 2017 . Jump up ^ BMallon ( 18
February 2014 ) . `` Netherlands Speed Skating Medal Sweeps '' . OlympStats . Archived from the original on 25 August 2017 . Retrieved 25 August 2017 . Jump up
^ `` Bergsma breaks Olympic record to lead fourth Dutch medal sweep '' . Xinhuanet. 19 February 2014 . Archived from the original on 23 September 2015 .
Retrieved 25 August 2017 . ^ Jump up to : `` 1924 Chamonix Winter Games '' . Sports Reference . Archived from the original on 25 August 2017 .
</item 7>

<item 8>
The 2018 Winter Olympics took place in PyeongChang, South Korea, February 9–25, with 102 events across 15 disciplines. New events included snowboard big air and
mixed-team competitions. North Korean athletes participated after negotiations; eligible Russians competed neutrally as Olympic Athletes from Russia following
doping sanctions, while NHL players stayed away. Alina Zagitova won women’s figure skating gold. Bermuda’s sole athlete, Tucker Murphy, finished 104th in
cross-country
</item 8>

<item 9>
1924 Winter Olympics medal table
Partly due to this , varying figures are reported for the number of participants . The International Olympic Committee ( IOC ) website suggests that 258
athletes from 16 nations participated in 16 events across 9 sports . In contrast , the Sports - Reference website lists 313 participants from 19 countries .
Bill Mallon , a prominent Olympic Games historian , quotes a figure of 291 competitors in his Historical Dictionary of the Olympic Movement . Meanwhile the
official report for the 1924 Summer and Winter Olympics listed 293 athletes from 17 nations . Finland placed second on the table , collecting four gold medals
amongst a total of eleven . Clas Thunberg won five of their medals , achieving a medal in each of the speed skating events he took part in ; collecting three
gold medals , one silver and one bronze . Eight of the competing nations achieved at least one gold medal , with only Belgium and the hosts , France , medalling
without winning a gold medal . One medal was reallocated in 1974 ; during the games , Thorleif Haug of Norway had been awarded the bronze medal in ski jumping ,
along with his three gold medals .
</item 9>

<item 10>
The women’s singles figure skating event at the 2018 PyeongChang Winter Olympics took place at Gangneung Ice Arena on February 21–23, with 30 skaters from 20
nations. Russia’s Alina Zagitova won gold with 239.57 points; teammate Evgenia Medvedeva took silver (238.26), and Canada’s Kaetlyn Osmond bronze (231.02).
Zagitova and Medvedeva set successive short-program world
</item 10>

<item 11>
1924 Winter Olympics medal table
Retrieved 20 September 2017 . Jump up ^ `` Anders Haugen 's belated bronze medal '' . Ski Jumping Hill Archive. 5 January 2006 . Archived from the original on
21 September 2017 . Retrieved 20 September 2017 . Jump up ^ `` Anders Haugen , Olympian ; Medal Was Delayed 50 Years '' . The New York Times . AP . 19 April
1984 . Archived from the original on 20 September 2017 . Jump up ^ `` Official Report of the 1924 Olympic Games ( PDF ) ( in French ) . International Olympic
Committee . 1924 . p. 661 . Archived ( PDF ) from the original on 26 February 2016 . Jump up ^ `` Chamonix 1924 / Speed Skating / 500m Men '' . International
Olympic Committee . Archived from the original on 27 March 2017 . Retrieved 25 August 2017 . Jump up ^ `` International Olympic Committee -- Chamonix 1924 Medal
Table '' . International Olympic Committee .
</item 11>

<item 12>
1924 Winter Olympics medal table
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 12>

<item 13>
2018 Winter Olympics
Numbers in parentheses indicate the number of medal events contested in each sports discipline . Alpine skiing ( 11 ) ( details ) Biathlon ( 11 ) ( details )
Bobsleigh ( 3 ) ( details ) Cross-country skiing ( 12 ) ( details ) Curling ( 3 ) ( details ) Figure skating ( 5 ) ( details ) Freestyle skiing ( 10 ) ( details
) Ice hockey ( 2 ) ( details ) Luge ( 4 ) ( details ) Nordic combined ( 3 ) ( details ) Short track speed skating ( 8 ) ( details ) Skeleton ( 2 ) ( details )
Ski jumping ( 4 ) ( details ) Snowboarding ( 10 ) ( details ) Speed skating ( 14 ) ( details ) Participating national Olympic committees ( edit ) A total of 90
teams have qualified at least one athlete so far ( 89 nations , and the delegation from Russia which will compete under the IOC flag ) . Ecuador , Eritrea ,
Kosovo , Malaysia , and Singapore are scheduled to make their Winter Olympics debut if they decide to participate .
</item 13>

<item 14>
1924 Winter Olympics medal table
A Norwegian historian discovered that there had been a scoring error , and an American , Anders Haugen , had actually finished in third place . As Haug had died
in 1934 , his daughter presented Haugen , aged 83 , with his medal . In the official report , the classification of nations is ranked not by medals , but rather
by `` points '' , which were awarded for each position from first to sixth ; not exclusively for gold , silver and bronze . Due to this , Czechoslovakia were
included in the table ahead of Belgium , due to two fourth - place finishes , one fifth and one sixth . Italy were also present , in twelfth , for their
solitary sixth place . Contents ( hide ) 1 Medal table 2 See also 3 Notes 4 References Medal table ( edit ) Clas Thunberg won five speed skating medals at the
games for Finland . The medal table is based on information provided by the IOC and is consistent with IOC convention in its published medal tables . By default
, the table is ordered by the number of gold medals the athletes from a nation have won ( in this context , a nation is an entity represented by a National
Olympic Committee ) .
</item 14>

<item 15>
2018 Winter Olympics
Louis 1908 London 1912 Stockholm 1916 Berlin 1920 Antwerp 1924 Paris 1928 Amsterdam 1932 Los Angeles 1936 Berlin 1940 Tokyo 1944 London 1948 London 1952
Helsinki 1956 Melbourne 1960 Rome 1964 Tokyo 1968 Mexico City 1972 Munich 1976 Montreal 1980 Moscow 1984 Los Angeles 1988 Seoul 1992 Barcelona 1996 Atlanta 2000
Sydney 2004 Athens 2008 Beijing 2012 London 2016 Rio de Janeiro 2020 Tokyo 2024 Paris 2028 Los Angeles 2032 TBD Winter Games 1924 Chamonix 1928 St. Moritz 1932
Lake Placid 1936 Garmisch - Partenkirchen 1940 Sapporo 1944 Cortina d'Ampezzo 1948 St.
</item 15>

<item 16>
1924 Winter Olympics medal table
Two bronze medals were awarded in the 500 metres speed skating event for the third place tie . Key * Host nation ( France ) 1924 Winter Olympics medal table
Rank NOC Gold Silver Bronze Total Norway ( NOR ) 7 6 17 Finland ( FIN ) 11 Austria ( AUT ) 0 Switzerland ( SUI ) 0 United States ( USA ) 6 Great Britain ( GBR )
7 Sweden ( SWE ) 0 8 Canada ( CAN ) 0 0 9 France ( FRA ) * 0 0 10 Belgium ( BEL ) 0 0 Total ( 10 NOCs ) 16 16 17 49 See also ( edit ) List of 1924 Winter
Olympics medal winners Notes ( edit ) Jump up ^ No country achieved more than two podium sweeps until the Netherlands in 2014 , but the record was tied prior to
that ; by Norway themselves in 1928 and 1932 , the Soviet Union in 1964 , East Germany in 1972 and 1984 , and Germany in 1998 . References ( edit ) ^ Jump up to
: `` 1924 Medal Tally '' .
</item 16>

<item 17>
Pyeongchang, after losing bids for the 2010 and 2014 Winter Olympics by three and four votes, respectively, won the 2018 Games in the first voting round with 63
of 95 votes. Munich received 25 votes; it could have become the first city to host both Summer and Winter Olympics, having hosted the 1972 Summer Games. Annecy
received seven votes after struggling to gain local public support.
</item 17>

<item 18>
1924 Winter Olympics medal table
The number of silver medals is taken into consideration next and then the number of bronze medals . If nations are still tied , equal ranking is given and they
are listed alphabetically . Two bronze medals were awarded in the 500 metres speed skating event for the third place tie .
</item 18>

<item 19>
Figure skating at the 2018 Winter Olympics – Ladies' singles
17 May 2016 . Retrieved 20 January 2018 . Jump up ^ `` Extract from ISU Communication 2097 '' . www.iceskating.org.uk/ . National Ice Skating Association ( UK )
. Retrieved 20 January 2018 . Jump up ^ Short program results Jump up ^ Free skating results Jump up ^ Final results Olympic champions in figure skating --
Ladies ' singles 1908 : Madge Syers ( GBR ) 1920 : Magda Julin ( SWE ) 1924 : Herma Szabo ( AUT ) 1928 : Sonja Henie ( NOR ) 1932 : Sonja Henie ( NOR ) 1936 :
Sonja Henie ( NOR ) 1948 : Barbara Ann Scott ( CAN ) 1952 : Jeannette Altwegg ( GBR ) 1956 : Tenley Albright ( USA ) 1960 : Carol Heiss ( USA ) 1964 : Sjoukje
Dijkstra ( NED ) 1968 : Peggy Fleming ( USA ) 1972 : Trixi Schuba ( AUT ) 1976 : Dorothy
</item 19>

<item 20>
Figure skating at the 2018 Winter Olympics – Ladies' singles
Fleming ( USA ) 1972 : Trixi Schuba ( AUT ) 1976 : Dorothy Hamill ( USA ) 1980 : Anett Pötzsch ( GDR ) 1984 : Katarina Witt ( GDR ) 1988 : Katarina Witt ( GDR )
1992 : Kristi Yamaguchi ( USA ) 1994 : Oksana Baiul ( UKR ) 1998 : Tara Lipinski ( USA ) 2002 : Sarah Hughes ( USA ) 2006 : Shizuka Arakawa ( JPN ) 2010 : Yuna
Kim ( KOR ) 2014 : Adelina Sotnikova ( RUS ) 2018 : Alina Zagitova ( OAR ) Record scores in figure skating Combined total ( Total ) Short program ( SP ) Free
skating ( FS ) Short dance ( SD ) Free dance ( FD ) Juniors ( J ) Men Total : Yuzuru Hanyu 330.43 SP : Yuzuru Hanyu 112.72 FS : Yuzuru Hanyu 223.
</item 20>
=== END ITEM id=375fbf4359d8042f ===

=== ITEM id=7dcfb4fbc18441f2 ===
Gold sentences and facts:
Sentence 0: 2017 World Series Team ( Wins ) Manager ( s ) Season Houston Astros ( 4 ) A.J. Hinch 101 -- 61 (. 623 ) Los Angeles Dodgers ( 3 ) Dave Roberts 104 -- 58 (. 642 ) Dates October 24 -- November 1 MVP George Springer ( Houston ) Umpires Phil Cuzzi ( Games 1 -- 2 ) , Gerry Davis ( crew chief ) , Laz Díaz , Dan Iassogna , Bill Miller , Paul Nauert , Mark Wegner ( Games 3 -- 7 ) ALCS Houston Astros defeated New York Yankees , 4 -- 3 NLCS Los Angeles Dodgers defeated Chicago Cubs , 4 -- 1 Broadcast Television Fox Fox Deportes MLB International TV announcers Joe Buck , John Smoltz , Ken Rosenthal , and Tom Verducci ( Fox ) Rolando Nichols , Carlos Álvarez , Edgar Gonzalez , and Jaime Motta ( Fox Deportes ) Matt Vasgersian and Buck Martinez ( MLB International ) Radio ESPN Radio ESPN Deportes Radio Sportstalk 790 ( HOU -- English ) FM 94.1 HD3 ( HOU -- Spanish ) AM 570 LA Sports ( LAD -- English ) Univision America 1020 ( LAD -- Spanish ) Radio Korea 1540 ( LAD -- Korean ) Radio announcers Dan Shulman and Aaron Boone ( ESPN ) Eduardo Ortega , Renato Bermúdez , José Francisco Rivera , and Orlando Hernández ( ESPN Deportes ) Robert Ford and Steve Sparks ( HOU -- English ) Alex Treviño and Francisco Romero ( HOU -- Spanish ) Charley Steiner and Rick Monday ( LAD -- English ) Jaime Jarrín and Jorge Jarrín ( LAD -- Spanish ) Richard Choi and Chong Ho Yim ( LAD -- Korean ) World Series Program ← 2016 World Series
  Fact 0.0: The 2017 World Series table lists the Houston Astros as the team with 4 wins.
  Fact 0.1: The 2017 World Series table lists the Los Angeles Dodgers as the team with 3 wins.
  Fact 0.2: A.J. Hinch managed the Houston Astros in the 2017 season, with a record of 101 wins and 61 losses (.623).
  Fact 0.3: Dave Roberts managed the Los Angeles Dodgers in the 2017 season, with a record of 104 wins and 58 losses (.642).
  Fact 0.4: The 2017 World Series was played from October 24 to November 1.
  Fact 0.5: George Springer of the Houston Astros was the MVP of the 2017 World Series.
  Fact 0.6: Phil Cuzzi was an umpire for Games 1 and 2 of the 2017 World Series.
  Fact 0.7: Gerry Davis was the crew chief umpire of the 2017 World Series.
  Fact 0.8: Laz Diaz was an umpire of the 2017 World Series.
  Fact 0.9: Dan Iassogna was an umpire of the 2017 World Series.
  Fact 0.10: Bill Miller was an umpire of the 2017 World Series.
  Fact 0.11: Paul Nauert was an umpire of the 2017 World Series.
  Fact 0.12: Mark Wegner was an umpire for Games 3 to 7 of the 2017 World Series.
  Fact 0.13: The Houston Astros defeated the New York Yankees 4 to 3 in the 2017 ALCS.
  Fact 0.14: The Los Angeles Dodgers defeated the Chicago Cubs 4 to 1 in the 2017 NLCS.
  Fact 0.15: The 2017 World Series was broadcast on Fox television.
  Fact 0.16: The 2017 World Series was broadcast on Fox Deportes.
  Fact 0.17: The 2017 World Series was broadcast on MLB International TV.
  Fact 0.18: Joe Buck, John Smoltz, Ken Rosenthal and Tom Verducci were TV announcers on Fox.
  Fact 0.19: Rolando Nichols, Carlos Alvarez, Edgar Gonzalez and Jaime Motta were TV announcers on Fox Deportes.
  Fact 0.20: Matt Vasgersian and Buck Martinez were TV announcers on MLB International.
  Fact 0.21: The 2017 World Series was broadcast on ESPN Radio.
  Fact 0.22: The 2017 World Series was broadcast on ESPN Deportes Radio.
  Fact 0.23: Sportstalk 790 carried the Houston Astros English radio broadcast.
  Fact 0.24: FM 94.1 HD3 carried the Houston Astros Spanish radio broadcast.
  Fact 0.25: AM 570 LA Sports carried the Los Angeles Dodgers English radio broadcast.
  Fact 0.26: Univision America 1020 carried the Los Angeles Dodgers Spanish radio broadcast.
  Fact 0.27: Radio Korea 1540 carried the Los Angeles Dodgers Korean radio broadcast.
  Fact 0.28: Dan Shulman and Aaron Boone were radio announcers on ESPN.
  Fact 0.29: Eduardo Ortega, Renato Bermudez, Jose Francisco Rivera and Orlando Hernandez were radio announcers on ESPN Deportes.
  Fact 0.30: Robert Ford and Steve Sparks were English radio announcers for the Houston Astros.
  Fact 0.31: Alex Trevino and Francisco Romero were Spanish radio announcers for the Houston Astros.
  Fact 0.32: Charley Steiner and Rick Monday were English radio announcers for the Los Angeles Dodgers.
  Fact 0.33: Jaime Jarrin and Jorge Jarrin were Spanish radio announcers for the Los Angeles Dodgers.
  Fact 0.34: Richard Choi and Chong Ho Yim were Korean radio announcers for the Los Angeles Dodgers.
  Fact 0.35: The 2017 World Series followed the 2016 World Series.
Sentence 1: The 2017 World Series was the championship series of Major League Baseball 's ( MLB ) 2017 season . The 113th edition of the World Series , it was played between October 24 and November 1 . The series was a best - of - seven playoff between the National League ( NL ) champion Los Angeles Dodgers and the American League ( AL ) champion Houston Astros . It was sponsored by the internet television service YouTube TV and officially known as the World Series presented by YouTube TV .
  Fact 1.0: The 2017 World Series was the championship series of Major League Baseball's 2017 season.
  Fact 1.1: The 2017 World Series was the 113th edition of the World Series.
  Fact 1.2: The 2017 World Series was played between October 24 and November 1.
  Fact 1.3: The 2017 World Series was a best-of-seven playoff.
  Fact 1.4: The 2017 World Series was played between the National League champion Los Angeles Dodgers.
  Fact 1.5: The 2017 World Series was played between the American League champion Houston Astros.
  Fact 1.6: The 2017 World Series was sponsored by the internet television service YouTube TV.
  Fact 1.7: The 2017 World Series was officially known as the World Series presented by YouTube TV.

Retrieved items:
<item 1>
Game seven
2006 NLCS St. Louis Cardinals New York Mets 3 -- 1 Shea Stadium , Flushing , Queens , New York Last postseason game at Shea Stadium . Yadier Molina hits a two -
run homer in the top of the ninth and Adam Wainwright strikes out Carlos Beltrán in the bottom of the ninth with the bases loaded to send the Cardinals to the
World Series where they would beat Detroit in five games . Most recent game seven in either LCS to be won by the road team . 2007 ALCS Boston Red Sox Cleveland
Indians 11 -- 2 Fenway Park , Boston , Massachusetts Boston overcomes a 3 - games - to - 1 deficit to win the pennant and would win the second World Series
championship in four years . Like four years ago , the result is a sweep , this time over the Colorado Rockies . 2008 ALCS Tampa Bay Rays Boston Red Sox 3 -- 1
Tropicana Field , St. Petersburg , Florida Matt Garza pitches Tampa Bay to its first American League Championship . The Rays would end up losing to the
Philadelphia Phillies in five games . 2012 NLCS San Francisco Giants St.
</item 1>

<item 2>
2017 World Series
Losing player 's share : $259,722.14 . Broadcasting ( edit ) Television ( edit ) Fox broadcast the series in the United States , with Joe Buck serving as the
play - by - play announcer , along with John Smoltz as color commentator and Ken Rosenthal and Tom Verducci as field reporters . Kevin Burkhardt hosted the
pregame shows , joined by analysts Keith Hernandez , David Ortiz , Alex Rodriguez , and Frank Thomas . Outside the United States , MLB International televised
the series , with Matt Vasgersian on play - by - play and Buck Martinez doing color commentary . After Game 7 , Correa proposed to his girlfriend , 2016 Miss
Texas USA winner Daniella Rodríguez , on live television during a postgame interview conducted by Rosenthal . She accepted . Ratings ( edit ) Downtown Houston
skyline during the 2017 World Series Further information : World Series television ratings This series turned out to be the 3rd highest rated since 2005 ,
trailing only the 2009 World Series and the 2016 World Series . For the second straight year , Game 5 beat out NBC Sunday Night Football in ratings .
</item 2>

<item 3>
2017 World Series
2017 World Series - wikipedia 2017 World Series Jump to : navigation , search 2017 World Series Team ( Wins ) Manager ( s ) Season Houston Astros ( 4 ) A.J.
Hinch 101 -- 61 (. 623 ) Los Angeles Dodgers ( 3 ) Dave Roberts 104 -- 58 (. 642 ) Dates October 24 -- November 1 MVP George Springer ( Houston ) Umpires Phil
Cuzzi ( Games 1 -- 2 ) , Gerry Davis ( crew chief ) , Laz Díaz , Dan Iassogna , Bill Miller , Paul Nauert , Mark Wegner ( Games 3 -- 7 ) ALCS Houston Astros
defeated New York Yankees , 4 -- 3 NLCS Los Angeles Dodgers defeated Chicago Cubs , 4 -- 1 Broadcast Television Fox Fox Deportes MLB International TV announcers
Joe Buck , John Smoltz , Ken Rosenthal , and Tom Verducci ( Fox ) Rolando Nichols , Carlos Álvarez , Edgar Gonzalez ,
</item 3>

<item 4>
2017 World Series
1997 1998 1999 2000s -- 2010s 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 See also Pre-World Series champions World Series
champions Most Valuable Players Starting pitchers Babe Ruth Award Commissioner 's Trophy World Series ring Appearances Streaks Droughts Series ( by franchise )
Broadcasters TV ratings ALCS NLCS ALDS NLDS ALWC NLWC Game 7 1989 Loma Prieta earthquake Dauvray Cup Temple Cup Chronicle - Telegraph Cup Book : World Series
Category : World Series Fox Major League Baseball Related programs The Cheap Seats ( 2010 -- 2011 ) MLB Whiparound Major League Baseball Game of the Week
Thursday Night Baseball ( 1997 -- 2001 ) This Week in Baseball ( 2000 -- 2011 ) Related articles DirecTV N3D FoxBox FoxTrax Scooter Television contracts ( cable
) MLB Network World Series television ratings National coverage Fox ( 1996 -- present ) FS1 ( 2014 -- present
</item 4>

<item 5>
American League
Louis Browns ( 1902 -- 1953 ) Washington Senators I ( 1901 -- 1960 ) Washington Senators II ( 1961 -- 1971 ) Championship play List of champions Championship
Series Division Series Wild Card winners Related articles Designated hitter Professional baseball Major League Baseball ( 2018 ) American League East Baltimore
Orioles Boston Red Sox New York Yankees Tampa Bay Rays Toronto Blue Jays Central Chicago White Sox Cleveland Indians Detroit Tigers Kansas City Royals Minnesota
Twins West Houston Astros Los Angeles Angels Oakland Athletics Seattle Mariners Texas Rangers National League East Atlanta Braves Miami Marlins New York Mets
Philadelphia Phillies Washington Nationals Central Chicago Cubs Cincinnati Reds Milwaukee Brewers Pittsburgh Pirates St. Louis Cardinals West Arizona
Diamondbacks Colorado Rockies Los Angeles Dodgers San Diego Padres San Francisco Giants Schedule Spring training Opening Day Jackie Robinson Day Civil Rights
Game All - Star Game Interleague play International games World Baseball Classic Postseason World Series Champions NL NL Champions NLCS NLDS AL AL Champions
ALCS ALDS Wild Card Game Appearances Streaks Droughts Series Business Draft Rule 5 Players Association Highest paid players Luxury tax Lockouts / strikes Winter
Meetings Hot stove league Transactions Media Logo Radio Television MLB.
</item 5>

<item 6>
2005 World Series
Wikinews has related news : Chicago White Sox win 2005 World Series baseball championship 2005 World Series at WorldSeries.com ( MLB.com ) 2005 World Series at
Baseball Almanac 2005 World Series at Baseball-Reference.com The 2005 Post-Season Games ( box scores and play - by - play ) at Retrosheet History of the World
Series - 2005 at The SportingNews . Archived from the original on 2008 . 2005 Postseason Schedule at MLB.com 2005 Major League Baseball postseason World Series
American League Championship Series National League Championship Series American League Division Series National League Division Series American League teams
Boston Red Sox Chicago White Sox Los Angeles Angels of Anaheim New York Yankees National League teams Atlanta Braves Houston Astros St. Louis Cardinals San
Diego Padres World Series No World Series was held in 1904 because the NL champions refused to participate ; no World Series was held in 1994 due to a players '
strike . 1900s -- 1910s 1900 1901 1902 1903 1904 1905 1906 1907 1908 1909 1910 1911 1912
</item 6>

<item 7>
2017 World Series
October 25 , 2017 , 5 : 17 pm ( PDT ) at Dodger Stadium in Los Angeles , California , 93 ° F ( 34 ° C ) , clear Team 5 6 7 8 9 10 11 Houston 0 0 0 0 0 0 7 14
Los Angeles 0 0 0 0 0 0 0 6 5 0 WP : Chris Devenski ( 1 -- 0 ) LP : Brandon McCarthy ( 0 -- 1 ) Home runs : HOU : Marwin González ( 1 ) , José Altuve ( 1 ) ,
Carlos Correa ( 1 ) , George Springer ( 1 ) LAD : Joc Pederson ( 1 ) , Corey Seager ( 1 ) , Yasiel Puig ( 1 ) , Charlie Culberson ( 1 ) Attendance : 54,293 The
starting pitchers for Game 2 were Rich Hill for the Dodgers and Justin Verlander for the Astros . The Astros scored first when Bregman drove in Josh Reddick
with a hit in the third inning .
</item 7>

<item 8>
2017 World Series
J. Pierzynski Harold Reynolds Frank Robinson Ken Singleton John Smoltz Jeff Torborg Tom Verducci Guest commentators Bret Boone David Cone Terry Francona Luis
Gonzalez Ozzie Guillén Al Leiter David Ortiz A.J. Pierzynski Lou Piniella Jimmy Rollins Nick Swisher Field reporters Erin Andrews Curt Menefee Chris Myers Ken
Rosenthal Studio hosts Greg Amsinger Kevin Burkhardt Chip Caray Brian Kenny Keith Olbermann Patrick O'Neal Chris Rose Rob Stone Jeanne Zelasko Studio analysts
Eric Byrnes Keith Hernandez Raúl Ibañez Gabe Kapler Kevin Kennedy Kevin Millar C.J. Nitkowski Dan Plesac Billy Ripken Pete Rose Mark Sweeney Frank Thomas Mitch
Williams Dontrelle Willis Dave Winfield Lore The Flip Play ( 2001 ) Steve Bartman ( 2003 ) Yankees -- Red Sox rivalry The 53 - Minute 7th Inning ( 2015 )
Regular season 1998 Major League Baseball home run record chase Philip Humber 's perfect game ( 2012 ) World Series games The Last Night of the Yankee Dynasty (
2001 ) Game 6 of the 2011 World Series Walk -
</item 8>

<item 9>
2005 World Series
J. Pierzynski Harold Reynolds Frank Robinson Ken Singleton John Smoltz Jeff Torborg Tom Verducci Guest commentators Bret Boone David Cone Terry Francona Luis
Gonzalez Ozzie Guillén Al Leiter David Ortiz A.J. Pierzynski Lou Piniella Jimmy Rollins Nick Swisher Field reporters Erin Andrews Curt Menefee Chris Myers Ken
Rosenthal Studio hosts Greg Amsinger Kevin Burkhardt Chip Caray Brian Kenny Keith Olbermann Patrick O'Neal Chris Rose Rob Stone Jeanne Zelasko Studio analysts
Eric Byrnes Keith Hernandez Raúl Ibañez Gabe Kapler Kevin Kennedy Kevin Millar C.J. Nitkowski Dan Plesac Billy Ripken Pete Rose Mark Sweeney Frank Thomas Mitch
Williams Dontrelle Willis Dave Winfield Lore The Flip Play ( 2001 ) Steve Bartman ( 2003 ) Yankees -- Red Sox rivalry The 53 - Minute 7th Inning ( 2015 )
Regular season 1998 Major League Baseball home run record chase Philip Humber 's perfect game ( 2012 ) World Series games The Last Night of the Yankee Dynasty (
2001 ) Game 6 of the 2011 World Series Walk -
</item 9>

<item 10>
2017 World Series
Sports Business Journal . Retrieved October 4 , 2017 . External links ( edit ) 2017 World Series at Baseball Reference 2017 Major League Baseball postseason
Part of the 2017 Major League Baseball season World Series American League Championship Series National League Championship Series American League Division
Series National League Division Series American League Wild Card Game National League Wild Card Game American League teams Boston Red Sox Cleveland Indians
Houston Astros Minnesota Twins New York Yankees National League teams Arizona Diamondbacks Chicago Cubs Colorado Rockies Los Angeles Dodgers Washington
Nationals World Series No World Series was held in 1904 because the NL champions refused to participate ; no World Series was held in 1994 due to a players '
strike . 1900s -- 1910s 1900 1901 1902 1903 1904 1905 1906 1907 1908 1909 1910 1911 1912 1913 1914 1915 1916 1917 1918 1919 1920s -- 1930s 1920 1921 1922 1923
1924 1925 1926 1927 1928 1929
</item 10>

<item 11>
2017 World Series
1951 NL tie - breaker series `` Shot Heard ' Round the World '' 1959 NL tie - breaker series 1962 NL tie - breaker series 1980 NL West tie - breaker game Orel
Hershiser 's scoreless innings streak Rivalries San Francisco Giants Los Angeles Angels New York Yankees Subway Series Hall of Fame members Walter Alston Roy
Campanella Don Drysdale Leo Durocher Burleigh Grimes Willie Keeler Sandy Koufax Vin Scully Tommy Lasorda Walter O'Malley Pee Wee Reese Branch Rickey Jackie
Robinson Wilbert Robinson Duke Snider Don Sutton Dazzy Vance Zack Wheat Key personnel Owner : Guggenheim Baseball Management President : Stan Kasten President
of Baseball Operations : Andrew Friedman General Manager : Farhan Zaidi Manager : Dave Roberts World Series Championships ( 6 ) 1955 1959 1963 1965 1981 1988
League pennants ( 23 ) American Association : 1889 National League : 1890 1899 1900 1916 1920 1941 1947 1949 1952 1953 1955 1956 1959 1963 1965
</item 11>

<item 12>
2005 World Series
1977 1978 1979 1980s -- 1990s 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000s -- 2010s 2000 2001 2002 2003 2005 2006
2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 See also Pre-World Series champions World Series champions Most Valuable Players Starting pitchers Babe Ruth
Award Commissioner 's Trophy World Series ring Appearances Streaks Droughts Series ( by franchise ) Broadcasters TV ratings ALCS NLCS ALDS NLDS ALWC NLWC Game 7
1989 Loma Prieta earthquake Dauvray Cup Temple Cup Chronicle - Telegraph Cup Book : World Series Category : World Series Chicago White Sox Based in Chicago ,
</item 12>

<item 13>
2017 World Series
Seattle Texas NL East Atlanta Miami NY Mets Philadelphia Washington NL Central Chi Cubs Cincinnati Milwaukee Pittsburgh St. Louis NL West Arizona Colorado LA
Dodgers San Diego San Francisco 2017 MLB draft 2017 All - Star Game 2017 MLB Little League Classic Players Weekend 2017 World Series Houston Astros 2017 World
Series champions 1 Carlos Correa 2 Alex Bregman 3 Cameron Maybin 4 George Springer ( World Series MVP ) 9 Marwin González 10 Yuli Gurriel 11 Evan Gattis 15
Carlos Beltrán 16 Brian McCann 21 Derek Fisher 22 Josh Reddick 27 José Altuve ( AL MVP ) 30 Juan Centeno 31 Collin McHugh 35 Justin Verlander ( ALCS MVP ) 36
Will Harris 41 Brad Peacock 43 Lance McCullers Jr . 44 Luke Gregerson 46 Francisco Liriano 47 Chris Devenski 50 Charlie Morton 53 Ken Giles 59 Joe Musgrove 60
Dallas Keuchel Manager 14 A.J.
</item 13>

<item 14>
2017 World Series
The series is officially known as the 2017 World Series Presented by YouTube TV . This sponsorship includes logo branding in - stadium and on official digital
properties , as well as commercial inventory during Fox 's telecasts of the games . See also ( edit ) Baseball portal Los Angeles portal Houston portal 2017
Korean Series 2017 Japan Series Notes ( edit ) Jump up ^ Except 1904 and 1994 , when the World Series was not held References ( edit ) Jump up ^ Macklin ,
Oliver ( October 24 , 2017 ) . `` Davis named chief of World Series ump crew '' . Major League Baseball . Retrieved October 24 , 2017 . Jump up ^ Spangler ,
Todd ( October 4 , 2017 ) . `` YouTube TV Swings for 2017 World Series Hits in MLB Pact '' . Variety . Retrieved November 2 , 2017 . We are just a week away
from the World Series presented by YouTube TV ^ Jump up to : Kramer , Daniel ( October 13 , 2017 ) . `` Overview of World Series home - field advantage '' .
Major League Baseball .
</item 14>

<item 15>
2017 World Series
The 113th edition of the World Series , it was played between October 24 and November 1 . The series was a best - of - seven playoff between the National League
( NL ) champion Los Angeles Dodgers and the American League ( AL ) champion Houston Astros . It was sponsored by the internet television service YouTube TV and
officially known as the World Series presented by YouTube TV . The Astros defeated the Dodgers , four games to three , to win their first World Series in
franchise history , and the first team from Texas to do so . Both teams set a World Series record with a combined total of 25 home runs throughout the entire
series , including a team record 15 home runs by the Astros , and hit a combined total of eight home runs in Game 2 to set the single game World Series mark .
Houston outfielder George Springer was named as the World Series Most Valuable Player ( MVP ) after hitting five home runs in the series to tie a World Series
record with Reggie Jackson in 1977 and Dodgers ' 2017 World Series representative Chase Utley in 2009 when he played for the Philadelphia Phillies .
</item 15>

<item 16>
2017 World Series
2018 World Series 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Related programs ESPN Major League Baseball
Major League Baseball Game of the Week Sunday Night Baseball Commentators All - Star Game ALCS ALDS NLCS NLDS World Series Lore 1998 Major League Baseball home
run record chase Death of Osama bin Laden Grand Slam Single Tie - breaker games 1998 NL Wild Card Playoff 1999 NL Wild Card Playoff 2007 NL Wild Card Playoff
2008 AL Central Playoff 2009 AL Central Playoff 2013 AL Wild Card tie - breaker Divisional Series games The Flip Play `` The Bug Game '' Roy Halladay 's
postseason no - hitter `` The Illegal Slide Game '' `` The 53 - Minute 7th Inning '' World Series games The Last Night of the Yankee Dynasty Game 6 of the 2011
World Series Walk - off Obstruction Chicago Cubs Steve Bartman ( 2003 ) Curse of the Billy Goat New York Yankees Yankees -- Red Sox rivalry Curse of the
</item 16>

<item 17>
2017 World Series
and Tom Verducci ( Fox ) Rolando Nichols , Carlos Álvarez , Edgar Gonzalez , and Jaime Motta ( Fox Deportes ) Matt Vasgersian and Buck Martinez ( MLB
International ) Radio ESPN Radio ESPN Deportes Radio Sportstalk 790 ( HOU -- English ) FM 94.1 HD3 ( HOU -- Spanish ) AM 570 LA Sports ( LAD -- English )
Univision America 1020 ( LAD -- Spanish ) Radio Korea 1540 ( LAD -- Korean ) Radio announcers Dan Shulman and Aaron Boone ( ESPN ) Eduardo Ortega , Renato
Bermúdez , José Francisco Rivera , and Orlando Hernández ( ESPN Deportes ) Robert Ford and Steve Sparks ( HOU -- English ) Alex Treviño and Francisco Romero (
HOU -- Spanish ) Charley Steiner and Rick Monday ( LAD -- English ) Jaime Jarrín and Jorge Jarrín ( LAD -- Spanish ) Richard Choi and Chong Ho Yim ( LAD --
Korean ) World Series Program ← 2016 World Series The 2017 World Series was the championship series of Major League Baseball 's ( MLB ) 2017 season .
</item 17>

<item 18>
Game seven
1966 1967 1968 1969 1970 1971 1972 1973 1976 1977 1978 1979 1980s -- 1990s 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999
2000s -- 2010s 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 See also Pre-World Series champions World Series champions Most
Valuable Players Starting pitchers Babe Ruth Award Commissioner 's Trophy World Series ring Appearances Streaks Droughts Series ( by franchise ) Broadcasters TV
ratings ALCS NLCS ALDS NLDS ALWC NLWC Game 7 1989 Loma Prieta earthquake Dauvray Cup Temple Cup Chronicle - Telegraph Cup Book : World Series Category : World
Series Stanley Cup Finals Stanley Cup awarded on challenge basis 1893 --
</item 18>

<item 19>
2017 World Series
`` Overview of World Series home - field advantage '' . Major League Baseball . Retrieved November 2 , 2017 . We are just a week away from the World Series
presented by YouTube TV Jump up ^ `` Astros , Dodgers complete record - setting World Series '' . ESPN . November 2 , 2017 . Retrieved November 2 , 2017 . ^
Jump up to : Castrovince , Anthony ( November 1 , 2017 ) . `` Springer swats his way to MVP honors '' . Major League Baseball . Retrieved November 2 , 2017 .
Jump up ^ Schoenfield , David ( November 2 , 2017 ) . `` George Springer wins World Series MVP , ties record with five homers '' . ESPN . Retrieved November 2 ,
2017 . Jump up ^ Whicker , Mark ( October 22 , 2017 ) . `` Whicker : Dodgers , Houston Astros try to rekindle their 80s rivalry '' . Orange County Register .
Retrieved October 25 , 2017 .
</item 19>

<item 20>
2017 World Series
1999 2000 2001 2002 2003 2005 2006 2015 2017 2019 2021 NL Division Series 1998 2000 2001 2002 2003 2005 2006 2014 2016 2018 2020 All - Star Game 1997 1999 2001
2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 2019 2020 2021 Music `` At Last '' `` Con te partirò '' `` Golden Autumn Day '' ``
The Golden Age '' `` Here Comes the Sun '' `` Na Na Hey Hey Kiss Him Goodbye '' `` On Top '' `` The Rising '' Scott Schreer `` The Scientist '' `` Stuck in a
Moment You Ca n't Get Out Of '' `` Time of Your Life '' `` Walk On '' Major League Baseball on ESPN Radio Play - by - play Charley Steiner ( 1998 -- 2001 ) Jon
Miller ( 1998 -- 2010 ) Dan
</item 20>
=== END ITEM id=7dcfb4fbc18441f2 ===

=== ITEM id=51b22540d43b5079 ===
Gold sentences and facts:
Sentence 0: Vladimir Petrovich Danilevich (Russian: Владимир Петрович Данилевич ; 4 September 1924 — 9 October 2001) was well-known Soviet and Russian Animator: who successfully worked as the film director, the screenwriter, the art director and the animator.
  Fact 0.0: Vladimir Petrovich Danilevich (Russian: Владимир Петрович Данилевич) was born on 4 September 1924.
  Fact 0.1: Vladimir Petrovich Danilevich died on 9 October 2001.
  Fact 0.2: Vladimir Petrovich Danilevich was a well-known Soviet animator.
  Fact 0.3: Vladimir Petrovich Danilevich was a well-known Russian animator.
  Fact 0.4: Vladimir Petrovich Danilevich successfully worked as a film director.
  Fact 0.5: Vladimir Petrovich Danilevich successfully worked as a screenwriter.
  Fact 0.6: Vladimir Petrovich Danilevich successfully worked as an art director.
  Fact 0.7: Vladimir Petrovich Danilevich successfully worked as an animator.
Sentence 1: Wolfgang Becker (born 22 June 1954) is a German film director and writer.
  Fact 1.0: Wolfgang Becker was born on 22 June 1954.
  Fact 1.1: Wolfgang Becker is a German film director.
  Fact 1.2: Wolfgang Becker is a German writer.
Sentence 2:  He is best known to the international audience for his work "Good Bye Lenin!
  Fact 2.0: Wolfgang Becker is best known to the international audience for his work "Good Bye Lenin!".
Sentence 3: " (2003).
  Fact 3.0: "Good Bye Lenin!" is from 2003.

Retrieved items:
<item 1>
Elem Klimov
Elem Germanovich Klimov (Russian: Эле́м Ге́рманович Кли́мов ; 9 July 1933 – 26 October 2003) was a Soviet Russian film director.

 He studied at VGIK, and was married to film director Larisa Shepitko.

 Klimov is best known in the West for his final film, 1985's "Come and See" ("Иди и смотри"), which follows a teenage boy in German-occupied Belarus during the
German-Soviet War and is often considered one of the greatest war films ever made.

 He also directed dark comedies, children's movies, and historical pictures.
</item 1>

<item 2>
Aleksandr Ivanovsky
Aleksandr Ivanovsky (1881–1968) was a Russian screenwriter and film director who worked during the Soviet era.

 Ivanovsky was awarded the Stalin Prize in 1941, for his work on the 1940 film "Musical Story".

 His 1944 operetta film "Silva" was one of the most popular releases in the Soviet Union that year.
</item 2>

<item 3>
Good Bye, Lenin!
Good Bye, Lenin!

 is a 2003 German tragicomedy film, directed by Wolfgang Becker.

 The cast includes Daniel Brühl, Katrin Saß, Chulpan Khamatova, and Maria Simon.

 Most scenes were shot at the Karl-Marx-Allee in Berlin and around Plattenbauten near Alexanderplatz.
</item 3>

<item 4>
Wolfgang Becker
Wolfgang Becker (born 22 June 1954) is a German film director and writer.

 He is best known to the international audience for his work "Good Bye Lenin!

" (2003).
</item 4>

<item 5>
Welcome, or No Trespassing
Welcome, or No Trespassing (Russian: Добро пожаловать, или Посторонним вход воспрещён , "Dobro pozhalovat, ili Postoronnim vkhod vospreshchyon " ) is a Soviet
movie by Elem Klimov made in 1964.

 It is a satirical comedy about the excessive restrictions that children face during their vacation in a Young Pioneer camp, imposed by their masters.

 Most of the actors are children, while the protagonist is the director Dynin, played by Yevgeniy Yevstigneyev.

 The film was selected to be screened in the Cannes Classics section of the 2015 Cannes Film Festival.
</item 5>

<item 6>
Dan Ouellette
Dan Ouellette is an American artist, illustrator, director, author and production designer.

 He began drawing as a child inspired by Escher, Dalí and Moebius.

 His drawings usually begin with very rough sketches and are intended to capture a moment of tension or eroticism.

 His art pushes his audience into areas where people feel less than comfortable, stating that the "US which is so puritanical, our bodies are usually a great
source of anxiety and fear".

 As a production designer, he has designed over fifteen independent feature films in the past decade as well as numerous commercials and music videos.

 He is best known as the director for the music videos "Blue" and "Looking Glass" by The Birthday Massacre, receiving over 4 million combined views on YouTube,
and has directed music videos for the industrial band Android Lust.

 He has done production design for many films over the years including "Chasing Sleep" starring Jeff Daniels.

 Dan's artwork is strongly themed around surrealism and mostly done in pencil.

 As an artist he has exhibited widely.

 He has been published in numerous anthology art books including "Bio-Mannerism" which also features work by H.R.
</item 6>

<item 7>
Vladimir Danilevich
Vladimir Petrovich Danilevich (Russian: Владимир Петрович Данилевич ; 4 September 1924 — 9 October 2001) was well-known Soviet and Russian Animator: who
successfully worked as the film director, the screenwriter, the art director and the animator.
</item 7>

<item 8>
Tabarly (soundtrack)
Tabarly is the original soundtrack album of the documentary film of the same title.

 It is composer Yann Tiersen's first soundtrack since 2003's "Good Bye Lenin!

" and first studio album since 2005's "Les Retrouvailles".

 The album was recorded in Ushant and at Qu'en reste-t-il?

 studio in Paris, mixed at Davout studios in Paris, mastered at Loud Mastering, and released through Virgin Records and EMI France in CD format on 16 July 2008.

 A special edition consisting of a CD plus a LP record was released through Ici, d'ailleurs... record label.
</item 8>

<item 9>
Devid Striesow
Devid Striesow (born 1 October 1973 in Bergen auf Rügen) is a German actor.

 He starred as "Sturmbannführer Herzog" (Bernhard Krüger) in Stefan Ruzowitzky's 2007 film "The Counterfeiters", which was awarded the Academy Award for Best
Foreign Language Film for that year.
</item 9>

<item 10>
Viennese Girls
Viennese Girls (German:Wiener Mädeln) is a 1945 historical musical film directed by Willi Forst and starring Forst, Anton Edthofer and Judith Holzmeister.

 The film was made by Wien-Film, a Vienna-based company set up after Austria had been incorporated into Greater Germany following the 1938 Anschluss.

 It was the third film in Forst's "Viennese Trilogy" which also included "Operetta" (1940) and "Vienna Blood" (1942).

 The film was finished in 1945, during the closing days of the Second World War.

 This led to severe delays in its release, which eventually took place in 1949 in two separate versions.

 One was released by the Soviet-backed Sovexport in the Eastern Bloc and the other by Forst.
</item 10>

<item 11>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 11>

<item 12>
Stefan Ruzowitzky
Stefan Ruzowitzky (born 25 December 1961) is an Austrian film director and screenwriter.
</item 12>

<item 13>
Good Bye Lenin! (soundtrack)
Good Bye Lenin!

 is the original soundtrack album of the film of the same title starring Daniel Brühl and Katrin Sass.
</item 13>

<item 14>
The Newcomer in The Cabbage
The Newcomer in The Cabbage (Russian: Пришелец в капусте ) is a 1989 short Soviet Russian stop-motion animation film by Vladimir Danilevich.

 It is the first film of a tetralogy about the adventures of The Newcomer Vaniusha and his friends.

 It was followed by "Vaniusha The Newcomer", "Vaniusha and The Space Pirate" and "Vaniusha and The Giant".
</item 14>

<item 15>
Farewell (1983 film)
Farewell (Russian: Прощание ) is a 1983 Soviet drama film based on Valentin Rasputin's novel "Farewell to Matyora" and directed by Elem Klimov.
</item 15>

<item 16>
The Farewell Party
The Farewell Party (Hebrew: מיתה טובה‎ ‎ Mita Tova) is a 2014 Israeli drama film about the use of a euthanasia device, directed by Tal Granit and Sharon Maymon.

 It was nominated for the Ophir Award for Best Film.

 The film was screened in the Venice Days section of the 71st Venice International Film Festival and has been selected to be screened in the Contemporary World
Cinema section at the 2014 Toronto International Film Festival.

 The film was also screened in the 44th edition of the International Film Festival Rotterdam, reaching the second place in the IFFR audience award.
</item 16>

<item 17>
Kurt Voss
Kurt Voss (born Kurt Christopher Peter Wössner) is an American film director, screenwriter and musician-songwriter.

 Voss's credits include Will Smith's debut "Where The Day Takes You"; the Justin Theroux, Alyssa Milano and Ice T action film "Below Utopia"; actress Jaime
Pressly's debut feature "", and rock and roll related films including "Down and Out with the Dolls" and "Ghost on The Highway: A Portrait of Jeffrey Lee Pierce
and The Gun Club".
</item 17>

<item 18>
Come and See
Come and See (Russian: Иди и смотри , "Idi i smotri"; Belarusian: Ідзі і глядзі , "Idzi i hlyadzi") is a 1985 Soviet war drama film directed by Elem Klimov,
with a screenplay by Klimov and Ales Adamovich, starring Aleksei Kravchenko and Olga Mironova.

 Set during the Nazi German occupation of the Byelorussian SSR, the film follows a young boy as he witnesses the atrocities committed on the populace.
</item 18>

<item 19>
Stefan Walz
Stefan Walz (born 1963) is a Swiss actor.

 His best known role is as Sigmund Jähn in the film "Good Bye, Lenin!

".
</item 19>

<item 20>
Operetta (film)
Operetta (German: Operette) is a 1940 musical film directed by Willi Forst and starring Forst, Maria Holst and Dora Komar.

 The film was made by Wien-Film, a Vienna-based company set up after Austria had been incorporated into Greater Germany following the 1938 Anschluss.

 It is the first film in director Willi Forst's "Viennese Trilogy" followed by "Vienna Blood" (1942) and "Viennese Girls" (1945).

 The film portrays the life of Franz Jauner (1832–1900), a leading musical figure in the city.

 It is both an operetta film and a Wiener Film.
</item 20>
=== END ITEM id=51b22540d43b5079 ===

=== ITEM id=5a0eafe540a6f863 ===
Gold sentences and facts:
Sentence 0: The Seven Days Battles were a series of six major battles over the seven days from June 25 to July 1, 1862, near Richmond, Virginia, during the American Civil War.
  Fact 0.0: The Seven Days Battles were a series of six major battles.
  Fact 0.1: The Seven Days Battles were fought over the seven days from June 25 to July 1, 1862.
  Fact 0.2: The Seven Days Battles were fought near Richmond, Virginia.
  Fact 0.3: The Seven Days Battles took place during the American Civil War.
Sentence 1: The Battle of Manila (February 3, 1945 – March 3, 1945) was a major battle of the Philippine campaign of 1944-45, during the Second World War.
  Fact 1.0: The Battle of Manila took place from February 3, 1945 to March 3, 1945.
  Fact 1.1: The Battle of Manila was a major battle of the Philippine campaign of 1944-45.
  Fact 1.2: The Battle of Manila took place during the Second World War.

Retrieved items:
<item 1>
Seven Days Union order of battle
The following Union Army units and commanders fought in the Seven Days Battles (from June 25 to July 1, 1862) of the American Civil War.

 Order of battle compiled from the army organization-return of casualties during the battle and the reports.

 The Confederate order of battle is listed separately.
</item 1>

<item 2>
Seven Days Battles
The Seven Days Battles were a series of six major battles over the seven days from June 25 to July 1, 1862, near Richmond, Virginia, during the American Civil
War.

 Confederate General Robert E. Lee drove the invading Union Army of the Potomac, commanded by Maj. Gen. George B. McClellan, away from Richmond and into a
retreat down the Virginia Peninsula.

 The series of battles is sometimes known erroneously as the Seven Days Campaign, but it was actually the culmination of the Peninsula Campaign, not a separate
campaign in its own right.
</item 2>

<item 3>
Battle of Glendale (Skye)
The Battle of Glendale was a battle fought on the Inner Hebridean island of Skye, between the MacDonalds of Sleat and the MacDonalds of Clanranald, against the
MacLeods of Harris and Dunvegan and the MacLeods of Lewis.

 According to MacLeod tradition preserved in the early 19th century, the battle was fought in about the year 1490; yet it has been recently suggested that the
battle more likely took place sometime after 1513.

 MacLeod tradition records that the battle was the 'most tremendous battle' that the clan ever fought—although the clan was victorious, it never fully recovered
from its severe losses.

 MacLeod tradition relates how the MacDonalds originally had the upper hand during the conflict, but when the MacLeod's sacred Fairy Flag was unfurled the
MacLeods gained heart and won the battle.
</item 3>

<item 4>
Battle of Bataan
The Battle of Bataan (7 January – 9 April 1942) represented the most intense phase of Imperial Japan's invasion of the Philippines during World War II.

 In January 1942, forces of the Imperial Japanese Army and Navy invaded Luzon along with several islands in the Philippine Archipelago after the bombing of the
American naval base at Pearl Harbor.

 The commander-in-chief of all Filipino and American forces in the islands, General Douglas MacArthur, consolidated all of his Luzon-based units on the Bataan
Peninsula to fight against the Japanese invaders.

 By this time, the Japanese controlled nearly all of Southeast Asia.

 The Bataan peninsula and the island of Corregidor were the only remaining Allied strongholds in the region.

 Despite a lack of supplies, Filipino and American forces managed to fight the Japanese for three months, engaging them initially in a fighting retreat
southward.

 As the combined Filipino and American forces made a last stand, the delay cost the Japanese valuable time and prevented immediate victory across the Pacific.
</item 4>

<item 5>
Battle of Bataan
The surrender at Bataan, with 76,000 soldiers surrendering in the Philippines altogether, was the largest in American and Filipino military histories, and was
the largest United States surrender since the American Civil War's Battle of Harper's Ferry.

 Soon afterwards, Filipino and American prisoners of war were forced into the Bataan Death March.
</item 5>

<item 6>
Battle of Guam (1944)
The Second Battle of Guam (21 July – 10 August 1944) was the American recapture of the Japanese-held island of Guam, a U.S. territory in the Mariana Islands
captured by the Japanese from the U.S. in the 1941 First Battle of Guam during the Pacific campaign of World War II.
</item 6>

<item 7>
Battle of Guam (1941)
The First Battle of Guam was an engagement during the Pacific War in World War II, and took place from 8 December to 10 December 1941 on Guam in the Mariana
Islands between Japan and the United States.

 The American garrison was defeated by Japanese forces on 10 December, which resulted in an occupation until the Second Battle of Guam in 1944.
</item 7>

<item 8>
Battle of Manila (1898)
The Battle of Manila, sometimes called the Mock Battle of Manila, was a land engagement which took place in Manila on August 13, 1898, at the end of the
Spanish–American War, four months after the decisive victory by Commodore Dewey's Asiatic Squadron at the Battle of Manila Bay.

 The belligerents were Spanish forces led by Governor-General of the Philippines Fermín Jáudenes, and American forces led by United States Army Brigadier
General Wesley Merritt and United States Navy Commodore George Dewey.

 American forces were supported by units of the Philippine Revolutionary Army, led by Emilio Aguinaldo.
</item 8>

<item 9>
Battle of Gaines's Mill
The Battle of Gaines's Mill, sometimes known as the First Battle of Cold Harbor or the Battle of Chickahominy River, took place on June 27, 1862, in Hanover
County, Virginia, as the third of the Seven Days Battles (Peninsula Campaign) of the American Civil War.

 Following the inconclusive Battle of Beaver Dam Creek (Mechanicsville) the previous day, Confederate General Robert E. Lee renewed his attacks against the
right flank of the Union Army, relatively isolated on the northern side of the Chickahominy River.

 There, Brig. Gen. Fitz John Porter's V Corps had established a strong defensive line behind Boatswain's Swamp.

 Lee's force was destined to launch the largest Confederate attack of the war, about 57,000 men in six divisions.

 Porter's reinforced V Corps held fast for the afternoon as the Confederates attacked in a disjointed manner, first with the division of Maj. Gen. A.P. Hill,
then Maj. Gen. Richard S. Ewell, suffering heavy casualties.

 The arrival of Maj. Gen. Stonewall Jackson's command was delayed, preventing the full concentration of Confederate force before Porter received some
reinforcements from the VI Corps.
</item 9>

<item 10>
Maryland Campaign
The Maryland Campaign—or Antietam Campaign—occurred September 4–20, 1862, during the American Civil War.

 Confederate Gen. Robert E. Lee's first invasion of the North was repulsed by the Army of the Potomac under Maj. Gen. George B. McClellan, who moved to
intercept Lee and his Army of Northern Virginia and eventually attacked it near Sharpsburg, Maryland.

 The resulting Battle of Antietam was the bloodiest single-day battle in American history and is widely considered one of the major turning points of the war.
</item 10>

<item 11>
Siege of Yorktown
The Siege of Yorktown, also known as the Battle of Yorktown, the Surrender at Yorktown, German Battle or the Siege of Little York, ending on October 19, 1781,
at Yorktown, Virginia, was a decisive victory by a combined force of American Continental Army troops led by General George Washington and French Army troops
led by the Comte de Rochambeau over a British Army commanded by British peer and Lieutenant General Charles Cornwallis.

 The culmination of the Yorktown campaign, the siege proved to be the last major land battle of the American Revolutionary War in the North American theater, as
the surrender by Cornwallis, and the capture of both him and his army, prompted the British government to negotiate an end to the conflict.

 The battle boosted faltering American morale and revived French enthusiasm for the war, as well as undermining popular support for the conflict in Great
Britain.
</item 11>

<item 12>
Battle of Germantown
The Battle of Germantown was a major engagement in the Philadelphia campaign of the American Revolutionary War.

 It was fought on October 4, 1777, at Germantown, Pennsylvania, between the British Army led by Sir William Howe, and the American Continental Army, with the
2nd Canadian Regiment, under George Washington.
</item 12>

<item 13>
Battle of Saipan
The Battle of Saipan was a battle of the Pacific campaign of World War II, fought on the island of Saipan in the Mariana Islands from 15 June to 9 July 1944.

 The Allied invasion fleet embarking the expeditionary forces left Pearl Harbor on 5 June 1944, the day before Operation Overlord in Europe was launched.

 The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division, commanded by Lieutenant General Holland Smith, defeated the 43rd
Infantry Division of the Imperial Japanese Army, commanded by Lieutenant General Yoshitsugu Saito.
</item 13>

<item 14>
Battle of Manila (1574)
The Battle of Manilla (1574) was a battle in the Manila area mainly in the location of what is now Parañaque between Chinese pirates, led by Limahong and the
Spanish colonial forces and their native allies.

 The battle occurred on November 29, 1574 when Limahong's fleet landed in the town of Parañaque and from there, began to assault the fortifications of
Intramuros.

 Initially, the inhabitants where disorganized and Limahong's forces routed them.

 Furthermore, the Chinese killed the Master-of-Camp of the Spanish, Martin De Goiti.

 This caused them to delay their assault on Manila as Martin de Goiti's house was an obstacle in their march.

 However, upon the arrival of a certain Filipino hero called, Galo, resistance started to organize.

 Under Galo's command, they were able to resist China-born Limahong until Mexico-born Juan de Salcedo arrived from Ilocos with 300 Ilocano Warriors and Limahong
was defeated and eventually forced to retreat.

 Thereafter Limahong abandoned his plans to invade Manila and instead, set up a temporary kingdom in Pangasinan.
</item 14>

<item 15>
Battle of Malvern Hill
The Battle of Malvern Hill, also known as the Battle of Poindexter's Farm, was fought on July 1, 1862 between the Confederate Army of Northern Virginia, led by
Gen. Robert E. Lee, and the Union Army of the Potomac under Maj. Gen. George B. McClellan.

 It was the final battle of the Seven Days Battles during the American Civil War, taking place on a 130 ft elevation of land known as Malvern Hill, near the
Confederate capital of Richmond, Virginia and just one mile (1.6 km) from the James River.

 Including inactive reserves, more than fifty thousand soldiers from each side took part, using more than two hundred pieces of artillery and three warships.
</item 15>

<item 16>
Battle of Blue Licks
The Battle of Blue Licks, fought on August 19, 1782, was one of the last battles of the American Revolutionary War.

 The battle occurred ten months after Lord Cornwallis's famous surrender at Yorktown, which had effectively ended the war in the east.

 On a hill next to the Licking River in what is now Robertson County, Kentucky (but was then in Kentucky County, Virginia), a force of about 50 American and
Canadian Loyalists along with 300 American Indians ambushed and routed 182 Kentucky militiamen.

 It was the last victory for the Loyalists and Natives during the frontier war.
</item 16>

<item 17>
Battle of Manila (1945)
The Battle of Manila (February 3, 1945 – March 3, 1945) was a major battle of the Philippine campaign of 1944-45, during the Second World War.

 It was fought by American and Filipino forces against Japanese troops in Manila, the capital city of the Philippines.

 The month-long battle, which resulted in the death of over 100,000 civilians and the complete devastation of the city, was the scene of the worst urban
fighting in the Pacific theater.

 Japanese forces committed mass murder against Filipino civilians during the battle.

 Along with massive loss of life, the battle also destroyed architectural and cultural heritage dating back to the city's foundation.

 The battle ended the almost three years of Japanese military occupation in the Philippines (1942–1945).

 The city's capture was marked as General Douglas MacArthur's key to victory in the campaign of reconquest.
</item 17>

<item 18>
Military history of Mexico
The military history of Mexico consists of several millennia of armed conflicts within what is now that nation's territory and includes activities of the
Mexican military in peacekeeping and combat related affairs worldwide.

 Wars between prehispanic peoples marked the beginning of Mexico's military history, the most notable of these fought in the form of a "flower war".

 After the Spanish conquest of Mexico in the 16th century, indigenous tribes were defeated by Spain, thus beginning a three century era of Spanish dominance.

 Mexico's struggle for independence began primarily in the 19th century, and was marked by internal conflict of early rulers after defeating the Spanish in
1821.

 The Mexican–American War in the mid 19th century ended in the defeat of Mexican forces, and the loss of two-fifths of the national territory.

 In the remainder of the 19th century, a series of conflicts began in Mexico, as the War of the Reform and the defeat of the French during their intervention in
Mexico marked events in that era.
</item 18>

<item 19>
Seven Days Confederate order of battle
The following Confederate States Army units and commanders fought in the Seven Days Battles (from June 25 to July 1, 1862) of the American Civil War.

 Order of battle compiled from the army organization during the battle, the casualty returns and the reports.

 The Union order of battle is listed separately.
</item 19>

<item 20>
Battle of Piqua
The Battle of Piqua, also known as the Battle of Pekowee or Pekowi, was part of the western campaign during the American Revolutionary War.

 Led by General George Rogers Clark, over 1,000 soldiers (among them Daniel Boone and Simon Kenton) crossed the Ohio River near present-day Cincinnati and
burned five Shawnee villages, including Old Chillicothe, along the Little Miami River.

 Peter Loramie's Store, a British trading post-located in what was later Fort Loramie, Ohio in Shelby County, Ohio-, was also burned by Clark's men.

 The Shawnee gradually withdrew during the first few days before finally engaging American forces 7 miles west of Springfield, Ohio on August 8, 1780.

 Joseph Rogers, a cousin of George Rogers Clark, had previously accompanied him to Kentucky and was later captured by the Shawnee near Maysville.

 Despite having been adopted by the tribe, he was killed during the battle while trying to join American forces.
</item 20>
=== END ITEM id=5a0eafe540a6f863 ===
