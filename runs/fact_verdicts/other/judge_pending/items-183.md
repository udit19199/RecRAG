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

=== ITEM id=66cc675b0af968df ===
Gold sentences and facts:
Sentence 0: Texas Bowl Academy Sports + Outdoors Texas Bowl Stadium NRG Stadium Location Houston , Texas Operated 2006 -- present Conference tie - ins Big 12 , SEC Previous conference tie - ins Big East / C - USA / MWC ( alternating years ) ( 2006 -- 2009 ) Big Ten ( 2010 -- 2013 ) Payout US $ 3 million per team ( as of 2015 ) Preceded by Houston Bowl Sponsors Meineke Car Care ( 2011 -- 2012 ) AdvoCare ( 2014 -- 2016 ) Academy Sports + Outdoors ( 2017 - present ) Former names Texas Bowl ( 2006 -- 2010 ) Meineke Car Care Bowl of Texas ( 2011 -- 2012 ) Texas Bowl ( 2013 ) AdvoCare V100 Texas Bowl ( 2014 -- 2016 ) 2016 matchup Texas A&M vs. Kansas State ( Kansas State 33 -- 28 ) 2017 matchup Missouri vs Texas ( Texas 33 -- 16 )
  Fact 0.0: The Texas Bowl is also called Texas Bowl Academy Sports + Outdoors Texas Bowl Stadium.
  Fact 0.1: The Texas Bowl is held at NRG Stadium.
  Fact 0.2: The Texas Bowl is located in Houston, Texas.
  Fact 0.3: The Texas Bowl has operated from 2006 to the present.
  Fact 0.4: The Texas Bowl's conference tie-ins are the Big 12 and the SEC.
  Fact 0.5: The Texas Bowl's previous conference tie-ins were the Big East, C-USA and MWC (alternating years) from 2006 to 2009.
  Fact 0.6: The Texas Bowl's previous conference tie-in was the Big Ten from 2010 to 2013.
  Fact 0.7: The Texas Bowl's payout is US $3 million per team as of 2015.
  Fact 0.8: The Texas Bowl was preceded by the Houston Bowl.
  Fact 0.9: Meineke Car Care sponsored the Texas Bowl from 2011 to 2012.
  Fact 0.10: AdvoCare sponsored the Texas Bowl from 2014 to 2016.
  Fact 0.11: Academy Sports + Outdoors has sponsored the Texas Bowl since 2017.
  Fact 0.12: A former name of the Texas Bowl was 'Texas Bowl' from 2006 to 2010.
  Fact 0.13: A former name of the Texas Bowl was 'Meineke Car Care Bowl of Texas' from 2011 to 2012.
  Fact 0.14: A former name of the Texas Bowl was 'Texas Bowl' in 2013.
  Fact 0.15: A former name of the Texas Bowl was 'AdvoCare V100 Texas Bowl' from 2014 to 2016.
  Fact 0.16: The 2016 Texas Bowl matchup was Texas A&M vs. Kansas State, which Kansas State won 33-28.
  Fact 0.17: The 2017 Texas Bowl matchup was Missouri vs Texas, which Texas won 33-16.

Retrieved items:
<item 1>
Penn State Nittany Lions football
625 ) , including a 15 -- 6 -- 1 (. 705 ) record in the major bowls ( Rose , Orange , Sugar , Fiesta , and Cotton ) . Coach Joe Paterno was responsible for most
of these bids and victories , compiling more appearances ( 37 ) than any other coach in college football en route to his bowl record of 24 -- 12 -- 1 (. 662 ) .
Paterno also has a record of 14 -- 5 -- 0 (. 737 ) in `` major '' bowls and is the only coach to have won all five major college bowls during his career . No .
Season Bowl Coach Opponent Result 1922 Rose Hugo Bezdek USC L , 3 -- 14 1947 Cotton Bob Higgins SMU T , 13 -- 13 1959 Liberty Rip Engle Alabama W , 7 -- 0 1960
Liberty Rip Engle Oregon W , 14 -- 12 5 1961 Gator Rip Engle Georgia Tech W , 30 -- 15 6 1962 Gator Rip Engle Florida L , 7 -- 17 7 1967 Gator Joe Paterno
Florida State T ,
</item 1>

<item 2>
Texas Bowl
It was also announced on December 30 , 2009 , that ESPN Plus would take over as part owner and operator of the game , while Lone Star Sports and Entertainment
will maintain a stake in the bowl , and would be carried on ESPN . Sponsors ( edit ) On April 12 , 2011 , ESPN announced Meineke Car Care signed a three - year
title sponsorship deal beginning in 2011 , changing name of the bowl to the Meineke Car Care Bowl of Texas . On February 12 , 2014 , it was announced that
AdvoCare will be the title sponsor for the bowl game . That sponsorship concluded after the 2016 game . On November 15 , 2017 , Academy Sports + Outdoors became
the new title sponsor of the bowl . Conference tie - ins ( edit ) On May 17 , 2007 , it was announced Conference USA would have a team in the 2007 Texas Bowl .
The Texas Bowl has a rotating commitment with the Big East Conference and Conference USA for 2006 -- 09 while the Big 12 Conference will have a team in all four
of those games .
</item 2>

<item 3>
2018 College Football Playoff National Championship
champions Mythical national championship Plus - One system Power Five conferences Championship games for each season are played in January , while semifinal
games are identified by season year , alternating between December and January Links to related articles 2017 -- 18 NCAA football bowl game season New Mexico (
Dec. 16 ) Las Vegas ( Dec. 16 ) Camellia ( Dec. 16 ) Cure ( Dec. 16 ) New Orleans ( Dec. 16 ) Boca Raton ( Dec. 19 ) Frisco ( Dec. 20 ) Gasparilla ( Dec. 21 )
Famous Idaho Potato ( Dec. 22 ) Bahamas ( Dec. 22 ) Armed Forces ( Dec. 23 ) Birmingham ( Dec. 23 ) Dollar General ( Dec. 23 ) Hawaii ( Dec. 24 ) Quick Lane (
Dec. 26 ) Heart of Dallas ( Dec. 26 ) Cactus ( Dec. 26 ) Independence ( Dec. 27 ) Pinstripe ( Dec. 27 ) Texas ( Dec. 27 ) Foster Farms ( Dec. 27 ) Military (
Dec. 28 ) Camping World ( Dec. 28 ) Alamo ( Dec.
</item 3>

<item 4>
Penn State Nittany Lions football
14 -- 30 45 2014 Pinstripe James Franklin Boston College W , 31 -- 30 46 2015 TaxSlayer James Franklin Georgia L , 17 -- 24 47 2016 Rose James Franklin USC L ,
49 - 52 48 2017 Fiesta James Franklin Washington W , 35 - 28 By game ( edit ) Bowl # Appearances Record Alamo Bowl 1999 , 2008 2 -- 0 Aloha Bowl 1 -- 0
Blockbuster Bowl 1990 , 1993 0 - 2 Citrus Bowl / Capital One Bowl 5 1988 , 1993 , 1998 , 2003 , 2010 2 -- 3 Cotton Bowl Classic 1948 , 1972 , 1975 2 -- 0 -- 1
Fiesta Bowl 7 1977 , 1980 , 1982 , 1987 , 1992 , 1997 , 2017 7 -- 0 Gator Bowl / TaxSlayer Bowl 5 1961 , 1962 , 1967 , 1976 ,
</item 4>

<item 5>
Penn State Nittany Lions football
43 -- 14 33 Fiesta Joe Paterno Texas W , 38 -- 15 34 1997 Citrus Joe Paterno Florida L , 6 -- 21 35 1998 Outback Joe Paterno Kentucky W , 26 -- 14 36 1999 Alamo
Joe Paterno Texas A&M W , 24 -- 0 37 2002 Capital One Joe Paterno Auburn L , 9 -- 13 38 2005 Orange Joe Paterno Florida State W , 26 -- 23 39 2006 Outback Joe
Paterno Tennessee W , 20 -- 10 40 2007 Alamo Joe Paterno Texas A&M W , 24 -- 17 41 2008 Rose Joe Paterno USC L , 24 -- 38 42 2009 Capital One Joe Paterno LSU W
, 19 -- 17 43 Outback Joe Paterno Florida L , 24 -- 37 44 2011 TicketCity Tom Bradley Houston L , 14 -- 30 45 2014 Pinstripe James Franklin Boston College W ,
</item 5>

<item 6>
Texas Bowl
November 15 , 2017 . Jump up ^ Murphy , Austin ; Wetzel , Dan ( 15 November 2010 ) . `` Does It Matter ? '' . Sports Illustrated . p. 47 . External links ( edit
) Official Website Texas Bowl 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 NRG Stadium ( 2006 -- present ) Broadcasters Previous Bowls Bluebonnet Bowl
Houston Bowl NCAA Division I FBS bowl games College Football Playoff Championship Game Cotton Fiesta Orange Peach Rose Sugar Other bowl games Alamo Arizona
Armed Forces Bahamas Belk Birmingham Boca Raton Cactus Camellia Camping World Citrus Cure Dollar General Famous Idaho Potato Foster Farms Frisco Gasparilla
Hawaii Heart of Dallas Holiday Independence Las Vegas Liberty Military Music City New Mexico New Orleans Outback Pinstripe Quick Lane Sun TaxSlayer Texas All -
Star games East -- West Shrine Game NFLPA Collegiate Bowl Senior Bowl Retrieved from `` https://en.wikipedia.org/w/index.
</item 6>

<item 7>
Texas Bowl
In July 2006 , the NFL Network acquired TV rights and naming rights to the bowl . Texas Bowl introduction ( edit ) The Texas Bowl name and logo were officially
unveiled on August 10 , 2006 , at a press conference along with conference affiliations for the bowl spots . The Big 12 , Big East and Conference USA will be
affiliated with the game , as well as Texas Christian University of the Mountain West . The 2006 matchup featured teams from the Big 12 and Big East Conferences
. On December 3 , 2006 , Rutgers accepted an invitation to play Kansas State in the inaugural Texas Bowl . `` We 're ecstatic about having Rutgers , '' Texas
Bowl director David Brady said . `` This is a top - 15 team that was three yards away from a BCS game . We could n't be happier to have them here . '' 2010
marked the eleventh consecutive year a bowl game has played in Houston , and the 40th year overall with a bowl game there ( the Bluebonnet Bowl lasted 29 years
) .
</item 7>

<item 8>
2018 College Football Playoff National Championship
Rodrigo Blankenship kick good 7 20 5 : 20 6 15 1 : 06 Alabama 43 - yard field goal by Andy Pappanastos 10 20 9 : 24 8 71 2 : 15 Alabama 30 - yard field goal by
Andy Pappanastos 13 20 3 : 49 8 66 3 : 21 Alabama Calvin Ridley 7 - yard touchdown reception from Tua Tagovailoa , Andy Pappanastos kick good 20 20 OT - 9
Georgia 51 - yard field goal by Rodrigo Blankenship 20 23 OT 25 Alabama DeVonta Smith 41 - yard touchdown reception from Tua Tagovailoa 26 23 `` TOP '' = time
of possession . For other American football terms , see Glossary of American football . 26 23 Statistics ( edit ) OT Total No. 4 Crimson Tide 0 0 10 10 6 26 No.
</item 8>

<item 9>
2018 College Football Playoff National Championship
28 ) Camping World ( Dec. 28 ) Alamo ( Dec. 28 ) Holiday ( Dec. 28 ) Belk ( Dec. 29 ) Cotton ( Dec. 29 ) Sun ( Dec. 29 ) Music City ( Dec. 29 ) Arizona ( Dec.
29 ) Fiesta ( Dec. 30 ) Liberty ( Dec. 30 ) Orange ( Dec. 30 ) TaxSlayer ( Dec. 30 ) Citrus ( Jan. 1 ) Outback ( Jan. 1 ) Peach ( Jan. 1 ) College Football
Playoff games : Rose ( semifinal ) ( Jan. 1 ) Sugar ( semifinal ) ( Jan. 1 ) National Championship Game ( Jan. 8 ) All - Star Games East -- West Shrine Game (
Jan. 20 ) NFLPA Collegiate Bowl ( Jan. 20 ) Senior Bowl ( Jan. 27 ) NCAA Football Championship Games Division I FBS 2007 * 2008 * 2009 * 2010 * 2011 * 2012 *
2013 * 2014 * 2015 * 2016 * 2017 * 2018 * 2019 *
</item 9>

<item 10>
Texas Bowl
Texas Bowl - wikipedia Texas Bowl Jump to : navigation , search `` AdvoCare V100 Bowl '' and `` AdvoCare Bowl '' redirect here . For the bowl game that AdvoCare
previously sponsored ( 2009 -- 13 ) , see Independence Bowl . Texas Bowl Academy Sports + Outdoors Texas Bowl Stadium NRG Stadium Location Houston , Texas
Operated 2006 -- present Conference tie - ins Big 12 , SEC Previous conference tie - ins Big East / C - USA / MWC ( alternating years ) ( 2006 -- 2009 ) Big Ten
( 2010 -- 2013 ) Payout US $ 3 million per team ( as of 2015 ) Preceded by Houston Bowl Sponsors Meineke Car Care ( 2011 -- 2012 ) AdvoCare ( 2014 -- 2016 )
Academy Sports + Outdoors ( 2017 - present ) Former names Texas Bowl ( 2006 -- 2010 ) Meineke Car Care Bowl of Texas ( 2011 -- 2012 ) Texas Bowl ( 2013 )
AdvoCare V100 Texas Bowl ( 2014 -- 2016 ) 2016 matchup Texas A&M vs.
</item 10>

<item 11>
Texas Bowl
820 MVPs ( edit ) Year MVP Team Position 2006 Ray Rice Rutgers RB 2007 Andy Dalton TCU QB 2008 Chase Clement Rice QB 2009 Ricky Dobbs Navy QB Mikel Leshoure
Illinois RB 2011 Ryan Tannehill Texas A&M QB 2012 Seth Doege Texas Tech QB 2013 Terrel Hunt Syracuse QB 2014 Brandon Allen Arkansas QB 2015 Leonard Fournette
LSU RB 2016 Jesse Ertz Kansas State QB 2017 Michael Dickson Texas Most appearances ( edit ) Teams with multiple appearances Rank Team Appearances Record T1
Kansas State 1 -- 1 T1 Texas 1 -- 1 T1 Texas A&M 1 -- 1 T1 Texas Tech 1 -- 1 T1 Minnesota 0 -- 2 T1 Missouri 0 -- 2 Teams with a single appearance Won :
Arkansas , Illinois , LSU , Navy , Rice , Rutgers , Syracuse , TCU Lost : Baylor , Houston , Northwestern , Western Michigan Appearances by Conference ( edit )
Through the December 2017 playing , there have been 12 games ( 24 total appearances ) . Rank Conference Appearances Wins Losses Pct .
</item 11>

<item 12>
Texas Bowl
Since 2017 , the game has been sponsored by Academy Sports + Outdoors . Contents ( hide ) 1 History 1.1 Replacing the Houston Bowl 1.2 Texas Bowl introduction
1.3 Sponsors 1.4 Conference tie - ins 1.5 Issues 2 Game results 3 MVPs 4 Most appearances 5 Appearances by conference 6 See also 7 References 8 External links
History ( edit ) Replacing the Houston Bowl ( edit ) Speculation surfaced questioning the long - term survival of the former Houston Bowl . The three - year
contract with EV1.net expired on December 31 , 2005 , leaving the bowl game without a title sponsor . A college football official told the Houston Chronicle
that the bowl was in danger of ceasing operations , as a result of the game losing its title sponsor and because the Houston Bowl still owed roughly $600,000 to
the Big 12 and Mountain West conferences following the 2005 game . However , the NCAA approved Lone Star Sports & Entertainment , a division of the Houston
Texans , who also play in Reliant Stadium , to take over game management .
</item 12>

<item 13>
Texas Bowl
Rank Conference Appearances Wins Losses Pct . Big 12 9 5 . 444 T2 SEC . 500 T2 Big Ten . 250 C - USA . 500 T5 ACC 0 1.000 T5 Big East 0 1.000 T5 Independents 0
1.000 T5 Mountain West 0 1.000 T5 MAC 0 . 000 Jump up ^ Rutgers ( 2006 ) appeared as a member of the Big East . Following the 2013 split of the original Big
East along football lines , the FBS schools reorganized as the new American Athletic Conference , which retains the charter of the original Big East . Jump up ^
Navy ( 2009 ) See also ( edit ) List of college bowl games List of Texas Bowl broadcasters References ( edit ) Jump up ^ `` College Bowl Game Payouts '' .
statisticbrain.com. 2015 . Jump up ^ Duarte , Joseph ( 18 April 2006 ) . `` Houston Bowl in jeopardy '' . Houston Chronicle . Retrieved 29 December 2015 . Jump
up ^ `` NFL Network gets bowl game in Houston '' .
</item 13>

<item 14>
Texas Bowl
Kansas State ( Kansas State 33 -- 28 ) 2017 matchup Missouri vs Texas ( Texas 33 -- 16 ) The Texas Bowl , officially the Academy Sports + Outdoors Texas Bowl
for sponsorship purposes , is a post-season NCAA - sanctioned Division I FBS college football bowl game first held in 2006 in Houston , Texas . The bowl
replaced the defunct Houston Bowl , which played annually from 2000 to 2005 , and before that the Bluebonnet Bowl , the first bowl game in Houston , played from
1959 through 1987 . From 2011 to 2012 , the game was sponsored by Meineke Car Care and officially known as the Meineke Car Care Bowl of Texas . The game was
then officially the AdvoCare V100 Texas Bowl from 2014 to 2016 , with AdvoCare as the title sponsor . Since 2017 , the game has been sponsored by Academy Sports
+ Outdoors .
</item 14>

<item 15>
Texas Bowl
Jump up ^ `` NFL Network gets bowl game in Houston '' . NFL.com. 20 July 2006 . Archived from the original on 23 August 2006 . Jump up ^ Chavez , Ana ( 29
August 2006 ) . `` Texas Bowl Board of Directors announced '' . houstontexans.com ( Press release ) . Jump up ^ Duarte , Joseph ( 3 December 2006 ) . `` Rutgers
to play in inaugural Texas Bowl '' . Houston Chronicle . Retrieved 29 December 2015 . Jump up ^ Rittenberg , Adam ( 12 April 2011 ) . `` Texas Bowl gains new
title sponsor '' . ESPN.com . Jump up ^ Cook , Kara ( 11 February 2014 ) . `` Advocare , LSSE excited for Texas Bowl partnership '' . houstontexans.com . Jump
up ^ `` ACADEMY SPORTS + OUTDOORS NAMED THE NEW TITLE SPONSOR OF THE TEXAS BOWL '' . academytexasbowl.com ( Press release ) . November 15 , 2017 .
</item 15>

<item 16>
2018 College Football Playoff National Championship
Scoring summary ( edit ) ( hide ) Scoring summary Quarter Time Drive Team Scoring information Score Plays Yards TOP Alabama Georgia 14 : 14 14 55 7 : 40 Georgia
41 - yard field goal by Rodrigo Blankenship 0 7 : 33 13 70 5 : 19 Georgia 27 - yard field goal by Rodrigo Blankenship 0 6 0 : 07 9 69 1 : 12 Georgia Mecole
Hardman 1 - yard touchdown run , Rodrigo Blankenship kick good 0 13 8 : 52 7 56 1 : 59 Alabama Henry Ruggs III 6 - yard touchdown reception from Tua Tagovailoa
, Andy Pappanastos kick good 7 13 6 : 52 93 1 : 55 Georgia Mecole Hardman 80 - yard touchdown reception from Jake Fromm ,
</item 16>

<item 17>
Texas Bowl
In 2007 , TCU took the place of the Big 12 team when Kansas and Oklahoma were put into the BCS , and Houston , a `` home team , '' represented C - USA . The
conferences would receive $612,500 each as per the rules of the agreements as usually , the Big East ( or Big 12 ) would have received $750,000 for playing and
C - USA would have received a $500,000 stipend for their team playing . Issues ( edit ) According to Sports Illustrated , in 2008 the bowl required Western
Michigan University to purchase 11,000 tickets at full price in order to accept the invitation to play in the bowl . The university was only able to sell 548
tickets at that price , forcing it to accept a $462,535 loss , before travel expenses , to pay for the privilege of playing in the bowl . Game results ( edit )
Season Date Time ( CST ) Teams Attendance TV 2006 December 28 7 : 00 PM Rutgers 37 Kansas State 10 52,210 NFL Network 2007 December 28 7 : 00 PM TCU 20 Houston
13 62,
</item 17>

<item 18>
Texas Bowl
097 2008 December 30 7 : 00 PM Rice 38 Western Michigan 14 58,880 2009 December 31 2 : 30 PM Navy 35 Missouri 13 69,441 ESPN December 29 5 : 00 PM Illinois 38
Baylor 14 68,211 2011 December 31 11 : 00 AM Texas A&M 33 Northwestern 22 68,395 2012 December 28 8 : 00 PM Texas Tech 34 Minnesota 31 50,386 2013 December 27 5
: 00 PM Syracuse 21 Minnesota 17 32,327 2014 December 29 8 : 00 PM Arkansas 31 Texas 7 71,115 2015 December 29 8 : 00 PM LSU 56 Texas Tech 27 71,307 2016
December 28 8 : 00 PM Kansas State 33 Texas A&M 28 68,412 2017 December 27 8 : 00 PM Texas 33 Missouri 16 67,
</item 18>

<item 19>
Texas Bowl
wikipedia.org/w/index.php?title=Texas_Bowl&oldid=817734724 '' Categories : College football bowls Texas Bowl American football in Texas Annual events in Texas
Annual sporting events in the United States Sports competitions in Texas Sports in Houston Recurring sporting events established in 2006 Talk Contents About
Wikipedia Français Edit links This page was last edited on 30 December 2017 , at 07 : 17 . Text is available under the Creative Commons Attribution - ShareAlike
License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the
Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 19>

<item 20>
2018 College Football Playoff National Championship
Alabama Crimson Tide bowl games 1926 Rose Bowl 1927 Rose Bowl 1931 Rose Bowl 1935 Rose Bowl 1938 Rose Bowl 1942 Cotton Bowl Classic 1943 Orange Bowl 1945 Sugar
Bowl 1946 Rose Bowl 1948 Sugar Bowl 1953 Orange Bowl 1954 Cotton Bowl Classic 1959 Liberty Bowl 1960 Bluebonnet Bowl 1962 Sugar Bowl 1963 Orange Bowl 1964 Sugar
Bowl 1965 Orange Bowl 1966 Orange Bowl 1967 Sugar Bowl 1968 Cotton Bowl Classic 1968 Gator Bowl 1969 Liberty Bowl 1970 Astro - Bluebonnet Bowl 1972 Orange Bowl
1973 Cotton Bowl Classic 1973 Sugar Bowl 1975 Orange Bowl 1975 Sugar Bowl 1976 Liberty Bowl 1978 Sugar Bowl 1979 Sugar Bowl 1980 Sugar Bowl 1981 Cotton Bowl
Classic 1982 Cotton Bowl Classic 1982 Liberty Bowl 1983 Sun Bowl 1985 Aloha Bowl 1986 Sun Bowl 1988 Hall of Fame Bowl 1988 Sun Bowl 1990 Sugar Bowl 1991 Fiesta
Bowl 1991 Blockbuster Bowl 1993 Sugar
</item 20>
=== END ITEM id=66cc675b0af968df ===

=== ITEM id=9879c29bdcd58520 ===
Gold sentences and facts:
Sentence 0: State Pre-Prohibition ( prior to 1919 ) Post-Prohibition ( after 1933 ) 1970s / 26th Amendment ( adopted in 1971 ) 1980s / Drinking Age Act of 1984 21st century Alabama Pre 1881 : None 1881 : 21 ( none with consent of parent ) 21 1975 : Lowered to 19 1986 : Raised to 21 21 ( no one underage is allowed consumption Section 28 - 1 ) Alaska ? 21 1970 : Lowered to 19 1984 : Raised to 21 with grandfather clause ( if born before January 1 , 1965 ) 21 Arizona ? 21 1972 : Lowered to 19 1985 : Raised to 21 21 Arkansas Pre 1925 : None 1925 : 21 21 21 21 21 California Pre 1891 : Regulated by municipality / county ( common age was 16 ) 1891 : 18 ( statewide ) 1933 : 21 21 21 21 ( except small amounts for religious ceremonies ) Colorado None 1945 : 18 : for beer 21 : for wine and liquor 18 Raised to 21 in 1987 21 Connecticut ? 21 1972 : Lowered to 18 1982 : Raised to 19 1983 : Raised to 20 1985 : Raised to 21 21 ( exemptions : ( 1 ) a person over age eighteen who is an employee or permit holder under section 30 - 90a and who possesses alcoholic liquor in the course of such person 's employment or business , ( 2 ) a minor who possesses alcoholic liquor on the order of a practicing physician , or ( 3 ) a minor who possesses alcoholic liquor while accompanied by a parent , guardian or spouse of the minor , who has attained the age of twenty - one . Nothing in this subsection shall be construed to burden a person 's exercise of religion under section 3 of article first of the Constitution of the state in violation of subsection ( a ) of section 52 - 571b . Delaware ? 21 1972 : Lowered to 20 1984 : Raised to 21 21 District of Columbia ? 18 : for beer and wine 21 : for liquor 18 : for beer and wine 21 : for liquor 1986 : Raised to 21 with grandfather clause . 21 Florida ? 18 1980 : 19 1985 : Raised to 21 with grandfather clause 21 Georgia ? 21 1972 : Lowered to 18 1984 : Raised to 19 1985 : Raised to 20 1986 : Raised to 21 21 Hawaii ? 21 1972 : Lowered to 18 1986 : Raised to 21 21 Idaho ? 20 : for beer 21 : for wine and liquor 1972 : Lowered to 19 ( all ) 1987 : Raised to 21 in 1987 ( Apr 11 ) with grandfather clause 21 Illinois 1872 : Age of majority ( none with written consent of parent ) pre 1961 : Age of majority 1961 : Raised to 21 1973 : Lowered to 19 : for beer and wine 21 : for liquor 1980 : Raised to 21 21 Indiana ? Post-1934 : 21 21 21 21 Iowa ? 21 1972 : Lowered to 19 in 1972 ( Jul 1 ) 1973 : Lowered to 18 in 1973 ( Jul 1 ) 1978 : Raised to 19 in 1978 ( Jul 1 ) 1986 : Raised to 21 in 1986 ( Jul 1 ) with grandfather clause . 21 Kansas ? 1949 : 18 : for beer and wine with less than 4 % ABV 21 : for liquor 18 : for beer and wine with less than 4 % ABV 21 : for beer and wine with 4 % ABV or more 21 : for liquor 1985 : Raised to 21 21 ( However , anyone under 21 may consume cereal malt beverages with parental supervision on their own property ) Kentucky ? 1938 : 21 21 21 21 Louisiana ? As of 1948 : 18 18 1987 : Raised to 21 de jure in 1987 , but de facto age was still 18 until 1995 due to a sale loophole . 1995 : De facto age raised to 21 in 1995 when loophole was closed . 1996 : In 1996 , briefly lowered by Louisiana Supreme Court to 18 until it reversed its decision , raising to 21 three months later . Other exceptions still remain . 21 ( Exceptions to state law include : For an established religious purpose ; When a person under twenty - one years of age is accompanied by a parent , spouse , or legal guardian twenty - one years of age or older ; For medical purposes when purchased as an over the counter medication , or when prescribed or administered by a licensed physician , pharmacist , dentist , nurse , hospital , or medical institution ; In a private residence , which shall include a residential dwelling and up to twenty contiguous acres , on which the dwelling is located , owned by the same person who owns the dwelling ; The sale , handling , transport , or service in dispensing of any alcoholic beverage pursuant to lawful ownership of an establishment or to lawful employment of a person under twenty - one years of age by a duly licensed manufacturer , wholesaler , or retailer of beverage alcohol . ) Maine ? 21 1969 : Lowered to 20 1972 : Lowered to 18 1977 : Raised to 20 1985 : Raised to 21 21 Maryland ? 21 1974 : Lowered to 18 : for beer and wine 21 : for liquor 1982 : Raised to 21 with grandfather clause 21 ( however anyone can drink when parents , spouses , teachers are present ) Massachusetts ? 21 1973 : Lowered to 18 1979 : Raised to 20 in 1979 ( Apr 16 ) Raised to 21 in 1985 21 Michigan ? 21 1972 : Lowered to 18 in 1972 ( Jan 1 ) 1978 : Raised to 19 in 1978 ( Dec 3 ) 1978 : Raised to 21 in 1978 ( Dec 21 ) , 18 days later . First state to raise age to 21 since it was lowered 21 Minnesota ? 21 1973 : Lowered to 18 ( June 1 ) 1976 : Raised to 19 ( Sept 1 ) First state to raise age after lowering . 1986 : Raised to 21 21 Mississippi ? 1966 : 18 : for beer and wine 21 : for liquor ( alcohol not legalized until 1966 ) 18 Raised to 21 in 1986 21 Missouri ? 1945 : 21 21 21 21 Montana ? 21 1971 : Lowered to 19 1973 : Lowered to 18 1979 : Raised to 19 1987 : Raised to 21 21 Nebraska ? 21 1969 : Lowered to 20 1972 : Lowered to 19 1980 : Raised to 20 1985 : Raised to 21 21 Nevada ? 1933 : 21 21 21 21 New Hampshire ? 21 1973 : Lowered to 18 1979 : Raised to 20 1985 : Raised to 21 21 New Jersey Before 1880 : None Post-1880 : 18 ( penalties only against businesses ) 21 1973 : Lowered to 18 1980 : Raised to 19 1983 : Raised to 21 21 New Mexico ? 1934 : 21 21 21 21 New York 21 18 18 1982 : Raised to 19 in 1982 ( Dec ) 1985 : Raised to 21 in 1985 ( Dec ) 21 North Carolina ? 18 18 : for beer and wine 21 : for liquor 1983 : 19 : for beer and wine 21 : for liquor 1986 : Raised to 21 in 1986 ( Sep 1 ) 21 North Dakota ? 1936 : 21 21 21 21 Ohio ? 1935 : 18 : for 3.2 % ABW beer 21 : for beer stronger than 3.2 % ABW , wine and liquor 18 : for 3.2 % ABW beer 21 : for beer stronger than 3.2 % ABW , wine and liquor 1982 : 19 : for 3.2 % ABW beer 21 : for beer stronger than 3.2 % ABW , wine and liquor 1982 : 19 : beer 21 : wine and liquor 1988 : 21 21 ( However , anyone can drink with parents or legal - age spouse ) Oklahoma ? Men : 21 Women : 18 : 3.2 % ABW beer 21 : for beer stronger than 3.2 % ABW , wine and liquor 1976 : Lowered to 18 ( for 3.2 % ABW beer ) for both sexes in 1976 ( Dec ) Last state to lower the drinking age . 1983 : Raised to 21 21 Oregon ? 1933 : 21 21 21 21 Pennsylvania ? 1935 : 21 21 21 21 Rhode Island ? 21 1970 : Lowered to 18 1980 : Raised to 19 1981 : Raised to 20 1984 : Raised to 21 21 South Carolina 21 1935 : 18 : for beer and wine 21 : for liquor 18 : for beer and wine 21 : for liquor 1984 : 19 : for beer and wine 21 : for liquor 1986 : Raised to 21 21 South Dakota ? 1934 : 21 ( all ) 1939 : Lowered to 18 : for 3.2 % beer Raised to 19 : for 3.2 % beer 1972 : 18 : for beer and wine 21 : for liquor 1984 : 19 : for beer and wine 21 : for liquor 1988 : Raised to 21 21 Tennessee Pre 1881 : None 1881 : 21 21 1964 : Lowered to 18 1979 : Raised to 19 1984 : Raised to 21 21 Texas Pre 1909 : 21 None ( with written permission of parent or guardian ) Post 1909 : 21 21 1973 : Lowered to 18 1981 : Raised to 19 1986 : Raised to 21 in 1986 ( Sep 1 ) 21 Utah ? 1935 : 21 21 21 21 Vermont ? 21 1971 : Lowered to 18 1986 : Raised to 21 21 Virginia ? 21 1974 : Lowered to 18 : for beer and wine ( 21 : for liquor remained ) 1981 : Raised to 19 for off - premises consumption 1983 : Raised to 19 ( all beer ) 1985 : Raised to 21 21 Washington `` Age of majority '' since 1877 21 21 21 21 West Virginia ? 18 : for beer and wine 21 : for liquor 1972 : Lowered to 18 ( all ) 1983 : Raised to 19 ( & 21 for non-residents ) 1986 : Raised to 21 21 Wisconsin 1839 -- 1866 : 18 : for wine and liquor None : for beer Post-1866 : 21 ( all ) 18 : for beer 21 : for wine and spirits 1957 : 21 : for residents of bordering states with age limit 21 . 1963 : Raised to 21 ( off - premises beer sales , remained 18 for on - premises ) . 1972 : Lowered to 18 ( all ) in 1972 ( Mar ) 1977 : Border state restriction lifted . 1984 : Raised to 19 1986 : Raised to 21 ( September 1 , 1986 ) 21 ( however anyone can drink when parents , spouses , teachers are present ) Wyoming ? 21 1973 : Lowered to 19 1988 : Raised to 21 in 1988 ( Jul 1 ) Last state to raise de jure drinking age to 21 21 American Samoa ? ? ? 21 ? 21 Northern Mariana Islands -- -- ? 21 ? 21 Puerto Rico ? 18 18 Kept at 18 despite 10 % highway funding penalty under Drinking Age Act . 18 Virgin Islands ? ? ? 18 18 Guam ? 21 ? 18 18 Raised to 21 in 2010
  Fact 0.0: The table lists each state's drinking age in five periods: pre-Prohibition (prior to 1919), post-Prohibition (after 1933), the 1970s (26th Amendment, adopted in 1971), the 1980s (Drinking Age Act of 1984), and the 21st century.
  Fact 0.1: Alabama had no drinking age before 1881.
  Fact 0.2: Alabama set its drinking age at 21 in 1881, with none with consent of parent.
  Fact 0.3: Alabama's drinking age was 21 after Prohibition.
  Fact 0.4: Alabama lowered its drinking age to 19 in 1975.
  Fact 0.5: Alabama raised its drinking age to 21 in 1986.
  Fact 0.6: Alabama's 21st-century drinking age is 21, and no one underage is allowed consumption under Section 28-1.
  Fact 0.7: Alaska's post-Prohibition drinking age was 21.
  Fact 0.8: Alaska lowered its drinking age to 19 in 1970.
  Fact 0.9: Alaska raised its drinking age to 21 in 1984, with a grandfather clause for those born before January 1, 1965.
  Fact 0.10: Alaska's 21st-century drinking age is 21.
  Fact 0.11: Arizona's post-Prohibition drinking age was 21.
  Fact 0.12: Arizona lowered its drinking age to 19 in 1972.
  Fact 0.13: Arizona raised its drinking age to 21 in 1985.
  Fact 0.14: Arizona's 21st-century drinking age is 21.
  Fact 0.15: Arkansas had no drinking age before 1925.
  Fact 0.16: Arkansas set its drinking age at 21 in 1925.
  Fact 0.17: Arkansas's drinking age stayed at 21 in the post-Prohibition, 1970s, 1980s and 21st-century periods.
  Fact 0.18: California was regulated by municipality or county before 1891, when the common age was 16.
  Fact 0.19: California set a statewide drinking age of 18 in 1891.
  Fact 0.20: California set its drinking age at 21 in 1933.
  Fact 0.21: California's drinking age stayed at 21 after 1933, except small amounts for religious ceremonies.
  Fact 0.22: Colorado had no drinking age before Prohibition.
  Fact 0.23: Colorado set its drinking age in 1945 at 18 for beer and 21 for wine and liquor.
  Fact 0.24: Colorado's drinking age was 18 in the 1970s.
  Fact 0.25: Colorado raised its drinking age to 21 in 1987.
  Fact 0.26: Colorado's 21st-century drinking age is 21.
  Fact 0.27: Connecticut's post-Prohibition drinking age was 21.
  Fact 0.28: Connecticut lowered its drinking age to 18 in 1972.
  Fact 0.29: Connecticut raised its drinking age to 19 in 1982.
  Fact 0.30: Connecticut raised its drinking age to 20 in 1983.
  Fact 0.31: Connecticut raised its drinking age to 21 in 1985.
  Fact 0.32: Connecticut's 21st-century drinking age is 21.
  Fact 0.33: Connecticut exempts a person over 18 who is an employee or permit holder under section 30-90a and who possesses alcoholic liquor in the course of such employment or business.
  Fact 0.34: Connecticut exempts a minor who possesses alcoholic liquor on the order of a practicing physician.
  Fact 0.35: Connecticut exempts a minor who possesses alcoholic liquor while accompanied by a parent, guardian or spouse of the minor who has attained the age of 21.
  Fact 0.36: Connecticut's age limit does not burden a person's exercise of religion under section 3 of article first of the state Constitution in violation of section 52-571b(a).
  Fact 0.37: Delaware's post-Prohibition drinking age was 21.
  Fact 0.38: Delaware lowered its drinking age to 20 in 1972.
  Fact 0.39: Delaware raised its drinking age to 21 in 1984.
  Fact 0.40: Delaware's 21st-century drinking age is 21.
  Fact 0.41: The District of Columbia set its drinking age at 18 for beer and wine and 21 for liquor.
  Fact 0.42: The District of Columbia's 1970s drinking age was 18 for beer and wine and 21 for liquor.
  Fact 0.43: The District of Columbia raised its drinking age to 21 in 1986, with a grandfather clause.
  Fact 0.44: The District of Columbia's 21st-century drinking age is 21.
  Fact 0.45: Florida's drinking age was 18 in the 1970s.
  Fact 0.46: Florida raised its drinking age to 19 in 1980.
  Fact 0.47: Florida raised its drinking age to 21 in 1985, with a grandfather clause.
  Fact 0.48: Florida's 21st-century drinking age is 21.
  Fact 0.49: Georgia's post-Prohibition drinking age was 21.
  Fact 0.50: Georgia lowered its drinking age to 18 in 1972.
  Fact 0.51: Georgia raised its drinking age to 19 in 1984.
  Fact 0.52: Georgia raised its drinking age to 20 in 1985.
  Fact 0.53: Georgia raised its drinking age to 21 in 1986.
  Fact 0.54: Georgia's 21st-century drinking age is 21.
  Fact 0.55: Hawaii's post-Prohibition drinking age was 21.
  Fact 0.56: Hawaii lowered its drinking age to 18 in 1972.
  Fact 0.57: Hawaii raised its drinking age to 21 in 1986.
  Fact 0.58: Hawaii's 21st-century drinking age is 21.
  Fact 0.59: Idaho's post-Prohibition drinking age was 20 for beer and 21 for wine and liquor.
  Fact 0.60: Idaho lowered its drinking age to 19 for all alcohol in 1972.
  Fact 0.61: Idaho raised its drinking age to 21 on April 11, 1987, with a grandfather clause.
  Fact 0.62: Idaho's 21st-century drinking age is 21.
  Fact 0.63: Illinois had a drinking age equal to the age of majority in 1872, with none with written consent of parent.
  Fact 0.64: Illinois's drinking age was the age of majority before 1961.
  Fact 0.65: Illinois raised its drinking age to 21 in 1961.
  Fact 0.66: Illinois lowered its drinking age to 19 for beer and wine in 1973, and kept 21 for liquor.
  Fact 0.67: Illinois raised its drinking age to 21 in 1980.
  Fact 0.68: Illinois's 21st-century drinking age is 21.
  Fact 0.69: Indiana's drinking age has been 21 since 1934.
  Fact 0.70: Indiana's drinking age was 21 in the 1970s, 1980s and 21st century.
  Fact 0.71: Iowa's post-Prohibition drinking age was 21.
  Fact 0.72: Iowa lowered its drinking age to 19 on July 1, 1972.
  Fact 0.73: Iowa lowered its drinking age to 18 on July 1, 1973.
  Fact 0.74: Iowa raised its drinking age to 19 on July 1, 1978.
  Fact 0.75: Iowa raised its drinking age to 21 on July 1, 1986, with a grandfather clause.
  Fact 0.76: Iowa's 21st-century drinking age is 21.
  Fact 0.77: Kansas set its post-Prohibition drinking age in 1949 at 18 for beer and wine under 4% ABV and 21 for liquor.
  Fact 0.78: Kansas's 1970s drinking age was 18 for beer and wine under 4% ABV, and 21 for beer and wine at 4% ABV or more and for liquor.
  Fact 0.79: Kansas raised its drinking age to 21 in 1985.
  Fact 0.80: Kansas's 21st-century drinking age is 21, but anyone under 21 may consume cereal malt beverages with parental supervision on their own property.
  Fact 0.81: Kentucky's drinking age was 21 from 1938 onward.
  Fact 0.82: Louisiana's drinking age was 18 as of 1948.
  Fact 0.83: Louisiana's drinking age was 18 in the 1970s.
  Fact 0.84: Louisiana's drinking age was raised to 21 de jure in 1987, but the de facto age stayed at 18 until 1995 because of a sale loophole.
  Fact 0.85: Louisiana's de facto drinking age was raised to 21 in 1995 when the loophole was closed.
  Fact 0.86: In 1996 the Louisiana Supreme Court briefly lowered the drinking age to 18, until it reversed its decision and raised it to 21 three months later.
  Fact 0.87: Louisiana's 21st-century drinking age is 21, with exceptions that remain.
  Fact 0.88: Louisiana's drinking age exception covers an established religious purpose.
  Fact 0.89: Louisiana's drinking age exception covers a person under 21 accompanied by a parent, spouse, or legal guardian who is 21 or older.
  Fact 0.90: Louisiana's drinking age exception covers medical purposes, when purchased as an over-the-counter medication or when prescribed or administered by a licensed physician, pharmacist, dentist, nurse, hospital, or medical institution.
  Fact 0.91: Louisiana's drinking age exception covers a private residence, including a residential dwelling and up to twenty contiguous acres on which the dwelling is located, owned by the same person who owns the dwelling.
  Fact 0.92: Louisiana's drinking age exception covers the sale, handling, transport, or service in dispensing of alcoholic beverages under lawful ownership of an establishment or lawful employment of a person under 21 by a duly licensed manufacturer, wholesaler, or retailer of beverage alcohol.
  Fact 0.93: Maine's post-Prohibition drinking age was 21.
  Fact 0.94: Maine lowered its drinking age to 20 in 1969.
  Fact 0.95: Maine lowered its drinking age to 18 in 1972.
  Fact 0.96: Maine raised its drinking age to 20 in 1977.
  Fact 0.97: Maine raised its drinking age to 21 in 1985.
  Fact 0.98: Maine's 21st-century drinking age is 21.
  Fact 0.99: Maryland's post-Prohibition drinking age was 21.
  Fact 0.100: Maryland lowered its drinking age to 18 for beer and wine in 1974, and kept 21 for liquor.
  Fact 0.101: Maryland raised its drinking age to 21 in 1982, with a grandfather clause.
  Fact 0.102: Maryland's 21st-century drinking age is 21, and anyone can drink when parents, spouses or teachers are present.
  Fact 0.103: Massachusetts's post-Prohibition drinking age was 21.
  Fact 0.104: Massachusetts lowered its drinking age to 18 in 1973.
  Fact 0.105: Massachusetts raised its drinking age to 20 on April 16, 1979.
  Fact 0.106: Massachusetts raised its drinking age to 21 in 1985.
  Fact 0.107: Massachusetts's 21st-century drinking age is 21.
  Fact 0.108: Michigan's post-Prohibition drinking age was 21.
  Fact 0.109: Michigan lowered its drinking age to 18 on January 1, 1972.
  Fact 0.110: Michigan raised its drinking age to 19 on December 3, 1978.
  Fact 0.111: Michigan raised its drinking age to 21 on December 21, 1978, 18 days later.
  Fact 0.112: Michigan was the first state to raise its age to 21 after lowering it.
  Fact 0.113: Michigan's 21st-century drinking age is 21.
  Fact 0.114: Minnesota's post-Prohibition drinking age was 21.
  Fact 0.115: Minnesota lowered its drinking age to 18 on June 1, 1973.
  Fact 0.116: Minnesota raised its drinking age to 19 on September 1, 1976.
  Fact 0.117: Minnesota was the first state to raise its drinking age after lowering it.
  Fact 0.118: Minnesota raised its drinking age to 21 in 1986.
  Fact 0.119: Minnesota's 21st-century drinking age is 21.
  Fact 0.120: Mississippi set a drinking age of 18 for beer and wine and 21 for liquor in 1966, when alcohol was legalized.
  Fact 0.121: Mississippi's drinking age was 18 in the 1970s.
  Fact 0.122: Mississippi raised its drinking age to 21 in 1986.
  Fact 0.123: Mississippi's 21st-century drinking age is 21.
  Fact 0.124: Missouri's drinking age was 21 from 1945 onward.
  Fact 0.125: Montana's post-Prohibition drinking age was 21.
  Fact 0.126: Montana lowered its drinking age to 19 in 1971.
  Fact 0.127: Montana lowered its drinking age to 18 in 1973.
  Fact 0.128: Montana raised its drinking age to 19 in 1979.
  Fact 0.129: Montana raised its drinking age to 21 in 1987.
  Fact 0.130: Montana's 21st-century drinking age is 21.
  Fact 0.131: Nebraska's post-Prohibition drinking age was 21.
  Fact 0.132: Nebraska lowered its drinking age to 20 in 1969.
  Fact 0.133: Nebraska lowered its drinking age to 19 in 1972.
  Fact 0.134: Nebraska raised its drinking age to 20 in 1980.
  Fact 0.135: Nebraska raised its drinking age to 21 in 1985.
  Fact 0.136: Nebraska's 21st-century drinking age is 21.
  Fact 0.137: Nevada's drinking age was 21 from 1933 onward.
  Fact 0.138: New Hampshire's post-Prohibition drinking age was 21.
  Fact 0.139: New Hampshire lowered its drinking age to 18 in 1973.
  Fact 0.140: New Hampshire raised its drinking age to 20 in 1979.
  Fact 0.141: New Hampshire raised its drinking age to 21 in 1985.
  Fact 0.142: New Hampshire's 21st-century drinking age is 21.
  Fact 0.143: New Jersey had no drinking age before 1880.
  Fact 0.144: New Jersey set a drinking age of 18 after 1880, with penalties only against businesses.
  Fact 0.145: New Jersey's post-Prohibition drinking age was 21.
  Fact 0.146: New Jersey lowered its drinking age to 18 in 1973.
  Fact 0.147: New Jersey raised its drinking age to 19 in 1980.
  Fact 0.148: New Jersey raised its drinking age to 21 in 1983.
  Fact 0.149: New Jersey's 21st-century drinking age is 21.
  Fact 0.150: New Mexico's drinking age was 21 from 1934 onward.
  Fact 0.151: New York's pre-Prohibition drinking age was 21.
  Fact 0.152: New York's post-Prohibition drinking age was 18.
  Fact 0.153: New York's drinking age was 18 in the 1970s.
  Fact 0.154: New York raised its drinking age to 19 in December 1982.
  Fact 0.155: New York raised its drinking age to 21 in December 1985.
  Fact 0.156: New York's 21st-century drinking age is 21.
  Fact 0.157: North Carolina's post-Prohibition drinking age was 18.
  Fact 0.158: North Carolina's 1970s drinking age was 18 for beer and wine and 21 for liquor.
  Fact 0.159: North Carolina's 1983 drinking age was 19 for beer and wine and 21 for liquor.
  Fact 0.160: North Carolina raised its drinking age to 21 on September 1, 1986.
  Fact 0.161: North Carolina's 21st-century drinking age is 21.
  Fact 0.162: North Dakota's drinking age was 21 from 1936 onward.
  Fact 0.163: Ohio's pre-Prohibition drinking age is unknown.
  Fact 0.164: Ohio set its post-Prohibition drinking age in 1935 at 18 for 3.2% ABW beer and 21 for beer stronger than 3.2% ABW, wine and liquor.
  Fact 0.165: Ohio's 1970s drinking age was 18 for 3.2% ABW beer and 21 for beer stronger than 3.2% ABW, wine and liquor.
  Fact 0.166: In 1982 Ohio set the age at 19 for 3.2% ABW beer and 21 for beer stronger than 3.2% ABW, wine and liquor.
  Fact 0.167: A second 1982 Ohio entry set the age at 19 for beer and 21 for wine and liquor.
  Fact 0.168: Ohio raised its drinking age to 21 in 1988.
  Fact 0.169: Ohio's 21st-century drinking age is 21, and anyone can drink with parents or a legal-age spouse.
  Fact 0.170: Oklahoma's drinking age was 21 for men and 18 for women for 3.2% ABW beer, and 21 for beer stronger than 3.2% ABW, wine and liquor.
  Fact 0.171: Oklahoma lowered its drinking age to 18 for 3.2% ABW beer for both sexes in December 1976.
  Fact 0.172: Oklahoma was the last state to lower the drinking age.
  Fact 0.173: Oklahoma raised its drinking age to 21 in 1983.
  Fact 0.174: Oklahoma's 21st-century drinking age is 21.
  Fact 0.175: Oregon's drinking age was 21 from 1933 onward.
  Fact 0.176: Pennsylvania's drinking age was 21 from 1935 onward.
  Fact 0.177: Rhode Island's post-Prohibition drinking age was 21.
  Fact 0.178: Rhode Island lowered its drinking age to 18 in 1970.
  Fact 0.179: Rhode Island raised its drinking age to 19 in 1980.
  Fact 0.180: Rhode Island raised its drinking age to 20 in 1981.
  Fact 0.181: Rhode Island raised its drinking age to 21 in 1984.
  Fact 0.182: Rhode Island's 21st-century drinking age is 21.
  Fact 0.183: South Carolina's pre-Prohibition drinking age was 21.
  Fact 0.184: South Carolina set its post-Prohibition drinking age in 1935 at 18 for beer and wine and 21 for liquor.
  Fact 0.185: South Carolina's 1970s drinking age was 18 for beer and wine and 21 for liquor.
  Fact 0.186: South Carolina's 1984 drinking age was 19 for beer and wine and 21 for liquor.
  Fact 0.187: South Carolina raised its drinking age to 21 in 1986.
  Fact 0.188: South Carolina's 21st-century drinking age is 21.
  Fact 0.189: South Dakota's drinking age was 21 for all alcohol in 1934.
  Fact 0.190: South Dakota lowered its drinking age to 18 for 3.2% beer in 1939 and raised it to 19 for 3.2% beer.
  Fact 0.191: South Dakota's 1972 drinking age was 18 for beer and wine and 21 for liquor.
  Fact 0.192: South Dakota's 1984 drinking age was 19 for beer and wine and 21 for liquor.
  Fact 0.193: South Dakota raised its drinking age to 21 in 1988.
  Fact 0.194: South Dakota's 21st-century drinking age is 21.
  Fact 0.195: Tennessee had no drinking age before 1881.
  Fact 0.196: Tennessee set its drinking age at 21 in 1881.
  Fact 0.197: Tennessee's post-Prohibition drinking age was 21.
  Fact 0.198: Tennessee lowered its drinking age to 18 in 1964.
  Fact 0.199: Tennessee raised its drinking age to 19 in 1979.
  Fact 0.200: Tennessee raised its drinking age to 21 in 1984.
  Fact 0.201: Tennessee's 21st-century drinking age is 21.
  Fact 0.202: Texas's drinking age was 21 before 1909, with none with written permission of parent or guardian.
  Fact 0.203: Texas's drinking age was 21 after 1909 and after Prohibition.
  Fact 0.204: Texas lowered its drinking age to 18 in 1973.
  Fact 0.205: Texas raised its drinking age to 19 in 1981.
  Fact 0.206: Texas raised its drinking age to 21 on September 1, 1986.
  Fact 0.207: Texas's 21st-century drinking age is 21.
  Fact 0.208: Utah's drinking age was 21 from 1935 onward.
  Fact 0.209: Vermont's post-Prohibition drinking age was 21.
  Fact 0.210: Vermont lowered its drinking age to 18 in 1971.
  Fact 0.211: Vermont raised its drinking age to 21 in 1986.
  Fact 0.212: Vermont's 21st-century drinking age is 21.
  Fact 0.213: Virginia's post-Prohibition drinking age was 21.
  Fact 0.214: Virginia lowered its drinking age to 18 for beer and wine in 1974, while 21 for liquor remained.
  Fact 0.215: Virginia raised its drinking age to 19 for off-premises consumption in 1981.
  Fact 0.216: Virginia raised its drinking age to 19 for all beer in 1983.
  Fact 0.217: Virginia raised its drinking age to 21 in 1985.
  Fact 0.218: Virginia's 21st-century drinking age is 21.
  Fact 0.219: Washington's drinking age has been the age of majority since 1877.
  Fact 0.220: Washington's drinking age was 21 from after Prohibition onward.
  Fact 0.221: West Virginia's post-Prohibition drinking age was 18 for beer and wine and 21 for liquor.
  Fact 0.222: West Virginia lowered its drinking age to 18 for all alcohol in 1972.
  Fact 0.223: West Virginia raised its drinking age to 19 in 1983, and to 21 for non-residents.
  Fact 0.224: West Virginia raised its drinking age to 21 in 1986.
  Fact 0.225: West Virginia's 21st-century drinking age is 21.
  Fact 0.226: Wisconsin's drinking age was 18 for wine and liquor, with none for beer, from 1839 to 1866.
  Fact 0.227: Wisconsin set its drinking age at 21 for all alcohol after 1866.
  Fact 0.228: Wisconsin's post-Prohibition drinking age was 18 for beer and 21 for wine and spirits.
  Fact 0.229: In 1957 Wisconsin set a 21 limit for residents of bordering states with an age limit of 21.
  Fact 0.230: In 1963 Wisconsin raised its age to 21 for off-premises beer sales, while it remained 18 for on-premises.
  Fact 0.231: Wisconsin lowered its drinking age to 18 for all alcohol in March 1972.
  Fact 0.232: Wisconsin lifted the border state restriction in 1977.
  Fact 0.233: Wisconsin raised its drinking age to 19 in 1984.
  Fact 0.234: Wisconsin raised its drinking age to 21 on September 1, 1986.
  Fact 0.235: Wisconsin's 21st-century drinking age is 21, and anyone can drink when parents, spouses or teachers are present.
  Fact 0.236: Wyoming's post-Prohibition drinking age was 21.
  Fact 0.237: Wyoming lowered its drinking age to 19 in 1973.
  Fact 0.238: Wyoming raised its drinking age to 21 on July 1, 1988.
  Fact 0.239: Wyoming was the last state to raise its de jure drinking age to 21.
  Fact 0.240: Wyoming's 21st-century drinking age is 21.
  Fact 0.241: American Samoa's listed drinking age is 21.
  Fact 0.242: The Northern Mariana Islands' listed drinking age is 21.
  Fact 0.243: Puerto Rico's post-Prohibition drinking age was 18.
  Fact 0.244: Puerto Rico's 1970s drinking age was 18.
  Fact 0.245: Puerto Rico kept its drinking age at 18 despite a 10% highway funding penalty under the Drinking Age Act.
  Fact 0.246: Puerto Rico's 21st-century drinking age is 18.
  Fact 0.247: The Virgin Islands' drinking age was 18 in the 1980s and in the 21st century.
  Fact 0.248: Guam's listed drinking age includes 21 and 18.
  Fact 0.249: Guam's 1980s and 21st-century drinking age was 18.
  Fact 0.250: Guam raised its drinking age to 21 in 2010.
Sentence 1: From 1976 to 1983 , several states voluntarily raised their purchase ages to 19 ( or , less commonly , 20 or 21 ) , in part to combat drunk driving fatalities . In 1984 , Congress passed the National Minimum Drinking Age Act , which required states to raise their ages for purchase and public possession to 21 by October 1986 or lose 10 % of their federal highway funds . By mid-1988 , all 50 states and the District of Columbia had raised their purchase ages to 21 ( but not Puerto Rico , Guam , or the Virgin Islands , see Additional Notes below ) . South Dakota and Wyoming were the final two states to comply with the age 21 mandate . The current drinking age of 21 remains a point of contention among many Americans , because of it being higher than the age of majority ( 18 in most states ) and higher than the drinking ages of most other countries . The National Minimum Drinking Age Act is also seen as a congressional sidestep of the tenth amendment . Although debates have not been highly publicized , a few states have proposed legislation to lower their drinking age , while Guam has raised its drinking age to 21 in July 2010 .
  Fact 1.0: From 1976 to 1983, several states voluntarily raised their purchase ages to 19 (or, less commonly, 20 or 21).
  Fact 1.1: The voluntary purchase-age increases from 1976 to 1983 were in part to combat drunk driving fatalities.
  Fact 1.2: In 1984 Congress passed the National Minimum Drinking Age Act.
  Fact 1.3: The National Minimum Drinking Age Act required states to raise their ages for purchase and public possession to 21 by October 1986 or lose 10% of their federal highway funds.
  Fact 1.4: By mid-1988, all 50 states and the District of Columbia had raised their purchase ages to 21.
  Fact 1.5: Puerto Rico, Guam, and the Virgin Islands had not raised their purchase ages to 21 by mid-1988.
  Fact 1.6: South Dakota and Wyoming were the final two states to comply with the age 21 mandate.
  Fact 1.7: The current drinking age of 21 remains a point of contention among many Americans.
  Fact 1.8: The current drinking age of 21 is higher than the age of majority, which is 18 in most states.
  Fact 1.9: The current drinking age of 21 is higher than the drinking ages of most other countries.
  Fact 1.10: The National Minimum Drinking Age Act is seen as a congressional sidestep of the tenth amendment.
  Fact 1.11: Debates over the drinking age have not been highly publicized.
  Fact 1.12: A few states have proposed legislation to lower their drinking age.
  Fact 1.13: Guam raised its drinking age to 21 in July 2010.

Retrieved items:
<item 1>
U.S. history of alcohol minimum purchase age by state
1983 : Raised to 21 21 Oregon ? 1933 : 21 21 21 21 Pennsylvania ? 1935 : 21 21 21 21 Rhode Island ? 21 1970 : Lowered to 18 1980 : Raised to 19 1981 : Raised to
20 1984 : Raised to 21 21 South Carolina 21 1935 : 18 : for beer and wine 21 : for liquor 18 : for beer and wine 21 : for liquor 1984 : 19 : for beer and wine
21 : for liquor 1986 : Raised to 21 21 South Dakota ?
</item 1>

<item 2>
U.S. history of alcohol minimum purchase age by state
1936 : 21 21 21 21 Ohio ? 1935 : 18 : for 3.2 % ABW beer 21 : for beer stronger than 3.2 % ABW , wine and liquor 18 : for 3.2 % ABW beer 21 : for beer stronger
than 3.2 % ABW , wine and liquor 1982 : 19 : for 3.2 % ABW beer 21 : for beer stronger than 3.2 % ABW , wine and liquor 1982 : 19 : beer 21 : wine and liquor
1988 : 21 21 ( However , anyone can drink with parents or legal - age spouse ) Oklahoma ? Men : 21 Women : 18 : 3.2 % ABW beer 21 : for beer stronger than 3.2 %
ABW , wine and liquor 1976 : Lowered to 18 ( for 3.2 % ABW beer ) for both sexes in 1976 ( Dec ) Last state to lower the drinking age . 1983 : Raised to 21 21
Oregon ?
</item 2>

<item 3>
U.S. history of alcohol minimum purchase age by state
1972 : Lowered to 18 ( all ) in 1972 ( Mar ) 1977 : Border state restriction lifted . 1984 : Raised to 19 1986 : Raised to 21 ( September 1 , 1986 ) 21 (
however anyone can drink when parents , spouses , teachers are present ) Wyoming ? 21 1973 : Lowered to 19 1988 : Raised to 21 in 1988 ( Jul 1 ) Last state to
raise de jure drinking age to 21 21 American Samoa ? ? ? 21 ? 21 Northern Mariana Islands -- -- ? 21 ? 21 Puerto Rico ? 18 18 Kept at 18 despite 10 % highway
funding penalty under Drinking Age Act . 18 Virgin Islands ? ? ? 18 18 Guam ? 21 ? 18 18 Raised to 21 in 2010 Additional Notes ( edit ) Contrary to popular
belief , since the National Minimum Drinking Age Act of 1984 , not all states specifically prohibit minors ' and young adults ' consumption of alcohol in
private settings .
</item 3>

<item 4>
U.S. history of alcohol minimum purchase age by state
Shortly after the ratification of the 21st amendment in December , most states set their purchase ages at 21 since that was the Voting age at the time . Most of
these limits remained constant until the early 1970s . From 1969 to 1976 , some 30 states lowered their purchase ages , generally to 18 . This was primarily
because the voting age was lowered from 21 to 18 in 1971 with the 26th amendment . A lot of states started to lower their minimum drinking age in response ,
most of this occurring in 1972 or 1973 . Twelve states kept their purchase ages at 21 since repeal of Prohibition and never changed them . From 1976 to 1983 ,
several states voluntarily raised their purchase ages to 19 ( or , less commonly , 20 or 21 ) , in part to combat drunk driving fatalities . In 1984 , Congress
passed the National Minimum Drinking Age Act , which required states to raise their ages for purchase and public possession to 21 by October 1986 or lose 10 %
of their federal highway funds .
</item 4>

<item 5>
U.S. history of alcohol minimum purchase age by state
Not only did it still allow 18 - to 20 - year - olds to consume in private , it contained a major loophole allowing bars and stores to sell alcohol to 18 - to
20 - year - olds without penalty ( despite purchase being technically illegal ) which meant that the de facto age was still 18 . In other words , the drinking
age was 21 only on paper . This loophole was closed in 1995 , but in 1996 the Louisiana Supreme Court declared a drinking age of 21 unconstitutional . That
briefly lowered the de jure purchase age to 18 , causing an uproar which prompted the Louisiana Supreme Court to reverse its decision , raising the age to 21
three months later . Other exceptions still remain to this day , including drinking in a private residence , and Louisiana still has some of the most liberal
general alcohol laws of any state . Some states were `` dry '' well before national Prohibition was enacted in 1919 , in some cases since achieving statehood .
Also , some states did not become fully `` wet '' until several years after the repeal of Prohibition in 1933 ( e.g.
</item 5>

<item 6>
U.S. history of alcohol minimum purchase age by state
1986 : Raised to 21 21 Mississippi ? 1966 : 18 : for beer and wine 21 : for liquor ( alcohol not legalized until 1966 ) 18 Raised to 21 in 1986 21 Missouri ?
1945 : 21 21 21 21 Montana ? 21 1971 : Lowered to 19 1973 : Lowered to 18 1979 : Raised to 19 1987 : Raised to 21 21 Nebraska ? 21 1969 : Lowered to 20 1972 :
Lowered to 19 1980 : Raised to 20 1985 : Raised to 21 21 Nevada ? 1933 : 21 21 21 21 New Hampshire ? 21 1973 : Lowered to 18 1979 : Raised to 20 1985 : Raised
to 21 21 New Jersey Before 1880 : None Post-1880 : 18 ( penalties only against businesses ) 21 1973 : Lowered to 18 1980 : Raised to 19 1983 : Raised to 21 21
New Mexico ?
</item 6>

<item 7>
U.S. history of alcohol minimum purchase age by state
21 1974 : Lowered to 18 : for beer and wine ( 21 : for liquor remained ) 1981 : Raised to 19 for off - premises consumption 1983 : Raised to 19 ( all beer )
1985 : Raised to 21 21 Washington `` Age of majority '' since 1877 21 21 21 21 West Virginia ? 18 : for beer and wine 21 : for liquor 1972 : Lowered to 18 ( all
) 1983 : Raised to 19 ( & 21 for non-residents ) 1986 : Raised to 21 21 Wisconsin 1839 -- 1866 : 18 : for wine and liquor None : for beer Post-1866 : 21 ( all )
18 : for beer 21 : for wine and spirits 1957 : 21 : for residents of bordering states with age limit 21 . 1963 : Raised to 21 ( off - premises beer sales ,
remained 18 for on - premises ) .
</item 7>

<item 8>
U.S. history of alcohol minimum purchase age by state
18 : for beer and wine 21 : for liquor 18 : for beer and wine 21 : for liquor 1986 : Raised to 21 with grandfather clause . 21 Florida ? 18 1980 : 19 1985 :
Raised to 21 with grandfather clause 21 Georgia ? 21 1972 : Lowered to 18 1984 : Raised to 19 1985 : Raised to 20 1986 : Raised to 21 21 Hawaii ? 21 1972 :
Lowered to 18 1986 : Raised to 21 21 Idaho ? 20 : for beer 21 : for wine and liquor 1972 : Lowered to 19 ( all ) 1987 : Raised to 21 in 1987 ( Apr 11 ) with
grandfather clause 21 Illinois 1872 : Age of majority ( none with written consent of parent ) pre 1961 : Age of majority 1961 : Raised to 21 1973 : Lowered to
19 : for beer and wine 21 : for liquor 1980 : Raised to 21 21 Indiana ?
</item 8>

<item 9>
U.S. history of alcohol minimum purchase age by state
New York Times . Retrieved 2009 - 09 - 06 . ^ Jump up to : ( 2 ) Exceptions to Minimum Age of 21 for Possession of Alcohol as of January 1 , 2010 , Alcohol
Policy Information System Jump up ^ http://www.legis.la.gov/legis/Law.aspx?d=78725 ^ Jump up to : `` Drinking ages set by the states '' . New York Times . June
27 , 1984 . Jump up ^ The Years of the Rat . Magazine.loyola.edu ( 2009 - 08 - 18 ) . Retrieved on 2011 - 06 - 22 . Jump up ^ Effects of Drunk Driving .
Drivingdrunk.org . Retrieved on 2011 - 06 - 22 . Jump up ^ `` Maryland increases drinking age to 21 '' . Gettysburg Times . Associated Press . February 26 ,
1982 . p. 3 . Jump up ^ `` Legal drinking age going up '' . Eugene Register - Guard . Associated Press .
</item 9>

<item 10>
U.S. history of alcohol minimum purchase age by state
1934 : 21 ( all ) 1939 : Lowered to 18 : for 3.2 % beer Raised to 19 : for 3.2 % beer 1972 : 18 : for beer and wine 21 : for liquor 1984 : 19 : for beer and
wine 21 : for liquor 1988 : Raised to 21 21 Tennessee Pre 1881 : None 1881 : 21 21 1964 : Lowered to 18 1979 : Raised to 19 1984 : Raised to 21 21 Texas Pre
1909 : 21 None ( with written permission of parent or guardian ) Post 1909 : 21 21 1973 : Lowered to 18 1981 : Raised to 19 1986 : Raised to 21 in 1986 ( Sep 1
) 21 Utah ? 1935 : 21 21 21 21 Vermont ? 21 1971 : Lowered to 18 1986 : Raised to 21 21 Virginia ?
</item 10>

<item 11>
U.S. history of alcohol minimum purchase age by state
1938 : 21 21 21 21 Louisiana ? As of 1948 : 18 18 1987 : Raised to 21 de jure in 1987 , but de facto age was still 18 until 1995 due to a sale loophole . 1995 :
De facto age raised to 21 in 1995 when loophole was closed . 1996 : In 1996 , briefly lowered by Louisiana Supreme Court to 18 until it reversed its decision ,
raising to 21 three months later . Other exceptions still remain .
</item 11>

<item 12>
U.S. history of alcohol minimum purchase age by state
State Pre-Prohibition ( prior to 1919 ) Post-Prohibition ( after 1933 ) 1970s / 26th Amendment ( adopted in 1971 ) 1980s / Drinking Age Act of 1984 21st century
Alabama Pre 1881 : None 1881 : 21 ( none with consent of parent ) 21 1975 : Lowered to 19 1986 : Raised to 21 21 ( no one underage is allowed consumption
Section 28 - 1 ) Alaska ? 21 1970 : Lowered to 19 1984 : Raised to 21 with grandfather clause ( if born before January 1 , 1965 ) 21 Arizona ?
</item 12>

<item 13>
U.S. history of alcohol minimum purchase age by state
21 1974 : Lowered to 18 : for beer and wine 21 : for liquor 1982 : Raised to 21 with grandfather clause 21 ( however anyone can drink when parents , spouses ,
teachers are present ) Massachusetts ? 21 1973 : Lowered to 18 1979 : Raised to 20 in 1979 ( Apr 16 ) Raised to 21 in 1985 21 Michigan ? 21 1972 : Lowered to 18
in 1972 ( Jan 1 ) 1978 : Raised to 19 in 1978 ( Dec 3 ) 1978 : Raised to 21 in 1978 ( Dec 21 ) , 18 days later . First state to raise age to 21 since it was
lowered 21 Minnesota ? 21 1973 : Lowered to 18 ( June 1 ) 1976 : Raised to 19 ( Sept 1 ) First state to raise age after lowering . 1986 : Raised to 21 21
Mississippi ?
</item 13>

<item 14>
U.S. history of alcohol minimum purchase age by state
Post-1934 : 21 21 21 21 Iowa ? 21 1972 : Lowered to 19 in 1972 ( Jul 1 ) 1973 : Lowered to 18 in 1973 ( Jul 1 ) 1978 : Raised to 19 in 1978 ( Jul 1 ) 1986 :
Raised to 21 in 1986 ( Jul 1 ) with grandfather clause . 21 Kansas ? 1949 : 18 : for beer and wine with less than 4 % ABV 21 : for liquor 18 : for beer and wine
with less than 4 % ABV 21 : for beer and wine with 4 % ABV or more 21 : for liquor 1985 : Raised to 21 21 ( However , anyone under 21 may consume cereal malt
beverages with parental supervision on their own property ) Kentucky ? 1938 : 21 21 21 21 Louisiana ?
</item 14>

<item 15>
U.S. history of alcohol minimum purchase age by state
By mid-1988 , all 50 states and the District of Columbia had raised their purchase ages to 21 ( but not Puerto Rico , Guam , or the Virgin Islands , see
Additional Notes below ) . South Dakota and Wyoming were the final two states to comply with the age 21 mandate . The current drinking age of 21 remains a point
of contention among many Americans , because of it being higher than the age of majority ( 18 in most states ) and higher than the drinking ages of most other
countries . The National Minimum Drinking Age Act is also seen as a congressional sidestep of the tenth amendment . Although debates have not been highly
publicized , a few states have proposed legislation to lower their drinking age , while Guam has raised its drinking age to 21 in July 2010 .
</item 15>

<item 16>
U.S. history of alcohol minimum purchase age by state
21 1972 : Lowered to 19 1985 : Raised to 21 21 Arkansas Pre 1925 : None 1925 : 21 21 21 21 21 California Pre 1891 : Regulated by municipality / county ( common
age was 16 ) 1891 : 18 ( statewide ) 1933 : 21 21 21 21 ( except small amounts for religious ceremonies ) Colorado None 1945 : 18 : for beer 21 : for wine and
liquor 18 Raised to 21 in 1987 21 Connecticut ?
</item 16>

<item 17>
U.S. history of alcohol minimum purchase age by state
21 1972 : Lowered to 18 1982 : Raised to 19 1983 : Raised to 20 1985 : Raised to 21 21 ( exemptions : ( 1 ) a person over age eighteen who is an employee or
permit holder under section 30 - 90a and who possesses alcoholic liquor in the course of such person 's employment or business , ( 2 ) a minor who possesses
alcoholic liquor on the order of a practicing physician , or ( 3 ) a minor who possesses alcoholic liquor while accompanied by a parent , guardian or spouse of
the minor , who has attained the age of twenty - one . Nothing in this subsection shall be construed to burden a person 's exercise of religion under section 3
of article first of the Constitution of the state in violation of subsection ( a ) of section 52 - 571b . Delaware ? 21 1972 : Lowered to 20 1984 : Raised to 21
21 District of Columbia ?
</item 17>

<item 18>
U.S. history of alcohol minimum purchase age by state
Other exceptions still remain . 21 ( Exceptions to state law include : For an established religious purpose ; When a person under twenty - one years of age is
accompanied by a parent , spouse , or legal guardian twenty - one years of age or older ; For medical purposes when purchased as an over the counter medication
, or when prescribed or administered by a licensed physician , pharmacist , dentist , nurse , hospital , or medical institution ; In a private residence , which
shall include a residential dwelling and up to twenty contiguous acres , on which the dwelling is located , owned by the same person who owns the dwelling ; The
sale , handling , transport , or service in dispensing of any alcoholic beverage pursuant to lawful ownership of an establishment or to lawful employment of a
person under twenty - one years of age by a duly licensed manufacturer , wholesaler , or retailer of beverage alcohol . ) Maine ? 21 1969 : Lowered to 20 1972 :
Lowered to 18 1977 : Raised to 20 1985 : Raised to 21 21 Maryland ?
</item 18>

<item 19>
U.S. history of alcohol minimum purchase age by state
1934 : 21 21 21 21 New York 21 18 18 1982 : Raised to 19 in 1982 ( Dec ) 1985 : Raised to 21 in 1985 ( Dec ) 21 North Carolina ? 18 18 : for beer and wine 21 :
for liquor 1983 : 19 : for beer and wine 21 : for liquor 1986 : Raised to 21 in 1986 ( Sep 1 ) 21 North Dakota ? 1936 : 21 21 21 21 Ohio ?
</item 19>

<item 20>
U.S. history of alcohol minimum purchase age by state
`` Compiled Statutes of New Jersey '' . Soney & Sage -- via Google Books . Jump up ^ `` THE REGION - Drinking Age of 21 Gains in Jersey '' . NYTimes.com . New
Jersey . 1982 - 06 - 11 . Retrieved 2016 - 09 - 10 . Jump up ^ Barbanel , Josh ( May 28 , 1984 ) . `` Raising New York Drinking Age to 21 '' . New York Times .
Jump up ^ `` Drinking Age of 21 Gains in Jersey '' . New York Times . June 11 , 1982 . Retrieved 2010 - 01 - 30 . `` New York will raise its legal age of 18 to
19 on Dec. 4 . Jump up ^ `` New York raising its drinking age to 21 in December '' . New York Times . June 19 , 1985 . Retrieved 2012 - 08 - 20 . The minimum
legal drinking age in New York State is rising from 19 to 21 on Dec. 1 .
</item 20>
=== END ITEM id=9879c29bdcd58520 ===

=== ITEM id=9b8519a243b3f12c ===
Gold sentences and facts:
Sentence 0:  It began in 1995 as the merger of two take-and-bake pizza companies: Papa Aldo's Pizza (founded in 1981) and Murphy's Pizza (founded in 1981).
  Fact 0.0: The company began in 1995.
  Fact 0.1: The company began as the merger of two take-and-bake pizza companies.
  Fact 0.2: One of the merged companies was Papa Aldo's Pizza.
  Fact 0.3: Papa Aldo's Pizza was founded in 1981.
  Fact 0.4: The other merged company was Murphy's Pizza.
  Fact 0.5: Murphy's Pizza was founded in 1981.
Sentence 1: Gino's Pizza and Spaghetti is a restaurant chain with 40 locations, most of them within the U.S. state of West Virginia.
  Fact 1.0: Gino's Pizza and Spaghetti is a restaurant chain.
  Fact 1.1: Gino's Pizza and Spaghetti has 40 locations.
  Fact 1.2: Most of Gino's Pizza and Spaghetti's locations are within the U.S. state of West Virginia.
Sentence 2:  The company was founded by Kenney Grant in 1961.
  Fact 2.0: The company was founded by Kenney Grant.
  Fact 2.1: The company was founded in 1961.

Retrieved items:
<item 1>
John Murphy (fiddle player)
John (Boss) Murphy (1875–1955) from The Leap, Churchtown, Co.

 Cork was a former farmer by profession, but possessed a keen interest in fiddle playing, and was renowned locally for his ability on the instrument.

 His father, William Murphy (1829–1911), was both a fiddle player and maker, indeed John was the proud owner of an instrument that had been made by his father.

 John’s father was his first fiddle teacher.

 His siblings, a brother and three sisters, also played the instrument but their interest in music waned as they reached adulthood and they did not continue to
play.

 John’s musical literacy was also gained primarily from his father, who had learnt to read music at a hedge school at Ballygrace in the locality taught by a
Thomas Croke.

 The same Thomas Croke, many years later, stayed for long periods of time in the Murphy household and would undoubtedly also have taught the young John
directly.
</item 1>

<item 2>
The material surveys fast-casual, casual-dining, and fast-food chains. Chipotle, listed as CMG, serves tacos and burritos internationally; McAlister’s has 400+
U.S. delis; Singapore-founded 4FINGERS sells crispy chicken across four countries; Captain D’s specializes in seafood; and Aladdin’s Eatery serves Lebanese
food. Other examples include global fried-chicken giant KFC, India’s Nirula’s, historic Chicken in the Rough,
</item 2>

<item 3>
Papa Gino's
Papa Gino's, Inc. is a restaurant chain based in Dedham, Massachusetts specializing in American-style pizza along with pasta, subs, salads, and a variety of
appetizers.

 There are over 150 Papa Gino's locations in Connecticut, Maine, Massachusetts, New Hampshire, and Rhode Island.
</item 3>

<item 4>
Lelio Marino
Lelio "Les" Marino (c. 1935 – November 12, 2004) was an American entrepreneur.

 Born in Chieti, Italy, he emigrated to the United States in 1958.

 He co-founded construction company Modern Continental in 1967 with business partner Kenneth Anderson, and grew it into a six billion-dollar group of companies
with interests in restaurants, marinas, and transportation services in addition to the core construction business.
</item 4>

<item 5>
Nirula's
Nirula's is India's oldest fast food restaurant chain.

 Based in North India and most popular in NCR Delhi, it was Delhi's first fast food restaurant, opening in Connaught Place in 1977.

 Today it has over 70 outlets in NCR Delhi, Bihar, Haryana, Madhya Pradesh, Punjab, Rajasthan and Uttar Pradesh states, offering a “Desi” version of Western
fast food items.

 Nirula's success has led them to branch out into other ventures which include, ‘Potpourri’, an Indian cuisine, casual dining restaurant chain; ‘Nirula's 21’,
ice cream parlour chain, in addition to pastry shops and two hotels in Noida and Panipat.

 Recently Nirula's opened its first franchise in Patna, their first outlet in the entire east zone.
</item 5>

<item 6>
Gino's Hamburgers
Gino's Hamburgers was a fast-food restaurant chain founded in Baltimore, Maryland, by Baltimore Colts defensive end Gino Marchetti and running back Alan Ameche,
along with their close friend Louis Fischer, in 1957.

 A new group of restaurants under the Gino's name involving some of the principals of the original chain was started in 2010.
</item 6>

<item 7>
Papa Murphy's Park
Papa Murphy's Park (formerly known as the Cal Expo Multi-Use Sports Field Facility and Bonney Field) is a sports venue located on the grounds of Cal Expo in
Sacramento, California.

 The soccer-specific stadium has a capacity of 11,569 and includes a full-sized (120 x 80 yard) soccer field.

 Papa Murphy's Park is the current home of Sacramento Republic FC soccer team and former home of PRO Rugby team, Sacramento Express.
</item 7>

<item 8>
Pizza 73
Pizza 73 is a Canadian restaurant chain that offers a number of different styles of pizza, along with chicken wings.

 It has been operated by Pizza Pizza since 2007.

 Toronto-based Pizza Pizza had acquired the restaurant for a total of $CAN70.2 million.

 There are 89 locations throughout Western Canada, which include the provinces of British Columbia, Alberta, and Saskatchewan.

 The restaurant's name originates from its original phone number: 473–7373.

 Founded by David Tougas and Guy Goodwin in 1985, Pizza 73 is headquartered in Edmonton, Alberta, Canada.
</item 8>

<item 9>
Panera Bread is a U.S.–Canada bakery-café chain headquartered near St. Louis, where it is called Saint Louis Bread Company. Indian entrepreneur Prem Ganapathy
founded Dosa Plaza, growing it to 45 outlets across four countries. Quebec’s independently franchised La Belle Province is sometimes open 24 hours. Gino’s
Hamburgers began in Baltimore in 1957 and relaunched in 2010. West Virginia-based Tudor’s Biscuit World serves breakfast and homestyle
</item 9>

<item 10>
Gino's East
Gino's East is a Chicago-based restaurant chain, notable for its deep-dish pizza (sometimes called Chicago-style pizza), and for its interior walls, which
patrons have covered in graffiti and etchings.

 The restaurant features deep-dish pizza baked in cast-iron pans, as well as sandwiches, soups and salads.
</item 10>

<item 11>
VIP's
VIP's, alternatively written Vip's, is a defunct restaurant chain in the Western United States that operated from 1968 until the late 1980s, based in Salem,
Oregon.

 With more than 50 locations, it was once the largest restaurant chain based in Oregon.

 It was a Denny's-style restaurant, a type that was commonly known at that time as a "coffee shop" but is now more commonly known as a casual dining restaurant.

 Most restaurants were located near freeways and were open 24 hours.

 At its peak, the chain had locations in five states: Oregon, Washington, Idaho, Nevada and northern California.
</item 11>

<item 12>
Lucky Luciano
Charles "Lucky" Luciano ( ; born Salvatore Lucania November 24, 1897 – January 26, 1962) was an Italian-American mobster and crime boss.

 Luciano is considered the father of modern organized crime in the United States for the establishment of the first Commission.

 He was also the first official boss of the modern Genovese crime family.

 He was, along with his associates, instrumental in the development of the National Crime Syndicate.
</item 12>

<item 13>
Prem Ganapathy
Prem Ganapathy is an Indian entrepreneur and businessman.

 He is the founder of the restaurant chain Dosa plaza.

 Starting with meager investment, he expanded Dosa plaza into a restaurant chain with 45 outlets in India, New Zealand, Oman, and UAE.
</item 13>

<item 14>
Papa Murphy's
Papa Murphy's, a business based in Vancouver, Washington, United States, is a take-and-bake pizza company.

 It began in 1995 as the merger of two take-and-bake pizza companies: Papa Aldo's Pizza (founded in 1981) and Murphy's Pizza (founded in 1981).

 The company and its franchisees operate more than 1,300 outlets in the United States and Canada.

 Papa Murphy's is the fifth-largest pizza chain in the United States.
</item 14>

<item 15>
Alessandro Scarlatti
Pietro Alessandro Gaspare Scarlatti (2 May 1660 – 22 October 1725) was an Italian Baroque composer, especially famous for his operas and chamber cantatas.

 He is considered the founder of the Neapolitan school of opera.

 He was the father of two other composers, Domenico Scarlatti and Pietro Filippo Scarlatti.
</item 15>

<item 16>
Gino's Pizza and Spaghetti
Gino's Pizza and Spaghetti is a restaurant chain with 40 locations, most of them within the U.S. state of West Virginia.

 The company was founded by Kenney Grant in 1961.

 Many locations are shared with Tudor's Biscuit World although the Gino's brand is exclusive to West Virginia.

 There is one located in Ohio, while there are stand alone Tudor's locations in eastern Kentucky, southern Ohio and southwest Virginia.

 Gino's serves pizza, spaghetti, sandwiches, and more.

 Company headquarters are located in Huntington, West Virginia and Nitro, West Virginia.
</item 16>

<item 17>
Joseph Todaro Jr.
Joseph "Big Joe" Todaro Jr. (born 1945 or 1946) is a Buffalo, New York businessman and former organized crime figure involved in labor racketeering,
loansharking, illegal gambling, narcotics, and murder for hire.

 Joe Todaro Jr. became a business agent for the Laborers' International Union of North America (LIUNA) Local 210.

 In 1984, Joe Todaro Jr. allegedly became the underboss of the Buffalo crime family after his father became the new head of the crime family, upon the
retirement of his predecessor Samuel "Sam the Farmer" Frangiamore.

 In 1990, Joe Todaro Jr. resigned as business agent following investigations on the local's alleged ties to organized crime.

 Outside of organized crime, Todaro operates La Nova Pizzeria, a popular pizza restaurant in Buffalo.
</item 17>

<item 18>
The Godfather (soundtrack)
The Godfather is the soundtrack from the film of the same name, released in 1972 by Paramount Records, and in 1991 on compact disc by MCA.

 Unless noted, the cues were composed by Nino Rota and conducted by Carlo Savina (who was credited on the LP, but not the CD).

 The song "I Have but One Heart" is sung by Al Martino, who performed it in the film as character Johnny Fontane.
</item 18>

<item 19>
Mario Gaoa
Mario Gaoa (born 1971) is a New Zealand actor, writer and director, best known as a member of the Naked Samoans comedy group.

 He is of Samoan descent.

 As part of the group he has appeared in the film Sione's Wedding; provided the voices of Sione Tapili and God in the animated series Bro'Town, which he also
co-writes; and acted in various Naked Samoans comedic theatre performances.

 He has also appeared in the film Nightmare Man and briefly in the television series .
</item 19>

<item 20>
James Marcello
James J. Marcello (born December 13, 1943), also known variously as Little Jimmy, Jimmy Light and as Jimmy the Man Marcello, is an imprisoned crime boss who was
a front boss for the Chicago Outfit criminal organization in the 1980s, 1990s and early 2000s.

 Organized crime observers identified Marcello as a figurehead during that period while the organization's day-to-day operations actually were run by John “No
Nose” DiFronzo, Joseph “Joey the Clown” Lombardo, Joseph “Joe the Builder” Andriacchi and Angelo J. LaPietra.

 Marcello is the Cousin of Michael Hayes Marcello, and a cousin of Robert Urbinatti.

 He is also the father of Rocco Marcello.
</item 20>
=== END ITEM id=9b8519a243b3f12c ===

=== ITEM id=d576cc945285c8fa ===
Gold sentences and facts:
Sentence 0: No. in series No. in season Title Directed by Written by Original air date Production code U.S. viewers ( millions ) 156 `` Playing Dead '' Michael Smith Antoinette Stella April 19 , 2009 ( 2009 - 04 - 19 ) ( USA ) May 6 , 2009 ( 2009 - 05 - 06 ) ( NBC ) 08009 4.57 Detectives Goren and Eames investigate the shooting of Stacy Hayes - Fitzgerald and her boyfriend Rick Siebert , two drug addicts who are blackmailing Stacy 's stepfather , Neil Hayes - Fitzgerald ( Scott Cohen ) , a politician running for mayor . Rick was killed in the shooting , but Stacy survived by playing dead for hours under his bleeding corpse until they were found by Stacy 's mother , Josie . After returning home from the hospital , Stacy attempts to commit suicide . After seeing how she reacts when Neil is around , Goren asks Stacy if she has been abused , but she denies it . Goren discovers that Stacy and her family moved to Switzerland for a year when she was in high school , and realizes that Stacy 's younger sister Sophie is actually her daughter by Neil . While questioning Neil and his mother , Camille ( Kathy Baker ) , it is revealed that she had Rick killed because he was threatening to expose Neil 's family scandal , thwarting his mayoral bid . 157 `` Rock Star '' Bill D'Elia Ed Zuckerman April 26 , 2009 ( 2009 - 04 - 26 ) ( USA ) May 13 , 2009 ( 2009 - 05 - 13 ) ( NBC ) 08008 4.10 Detective Wheeler and her new partner , Detective Zack Nichols , investigate the stabbing of an artist , who was found in a neighborhood rife with ethnic tensions . 158 `` Identity Crisis '' Michael Smith Pamela Wechsler May 3 , 2009 ( 2009 - 05 - 03 ) ( USA ) May 20 , 2009 ( 2009 - 05 - 20 ) ( NBC ) 08005 3.14 Two young brothers live with their schizophrenic mother , who dies in the bathtub by electrocution . They are questioned about the turn of events , and the younger brother Anthony tells police that he saw his brother Tommy push the electric heater into the tub . The two are subsequently separated and put into foster care . Twenty years later , Anthony reappears in Tommy 's life , and Tommy responds by shooting him . Goren and Eames are brought in to investigate the murder , and Rodgers tells them that the victim , Anthony , was dying from lymphoma . Meanwhile , over the years Tommy ( Sam Trammell ) has been living a mysterious life , pretending that he is a graduate of Princeton University and taking on false identities . He rents a house on Nantucket under the name Tyler Chisholm , and the owner 's daughter takes a liking to him . The owner is suspicious and runs a background credit check on `` Tyler . '' The credit check is reported to the detectives , as Tyler Chisholm was one of the names noted when interviewing people at the Princeton Eating Club . They travel to Nantucket , where they find Tommy and take him into custody . Back in New York , Eames questions the owner 's daughter and asks if there was anything strange or out of the ordinary that she could recall . She tells Eames that she remembers Tommy throwing something into the water and staring at it . Goren then questions Tommy and reveals that Anthony did not return to bring back old memories and haunt Tommy , but to make amends because of his imminent death . 159 `` In Treatment '' Jean de Segonzac Timothy J. Lea May 10 , 2009 ( 2009 - 05 - 10 ) ( USA ) May 27 , 2009 ( 2009 - 05 - 27 ) ( NBC ) 08010 3.14 Detectives Nichols and Wheeler investigate the murder of a Wall Street executive who is murdered during a gala . Nichols believes that his company is more involved with the case than they have admitted to the police . During the investigation the detectives discover that news of a falling stock , which plunged more after news of a fraud investigation , is tied to this murder . However , their investigation leads them to a treatment clinic , where their prime suspect is under the care of a controlling psychiatrist ( Dennis Boutsikaris ) . 160 5 `` Faithfully '' Jean de Segonzac Antoinette Stella May 17 , 2009 ( 2009 - 05 - 17 ) ( USA ) June 29 , 2009 ( 2009 - 06 - 29 ) ( NBC ) 08001 3.70 When a devout celebrity doctor is murdered , Goren and Eames enter the unexpectedly steamy world behind the pulpit . 161 6 `` Astoria Helen '' Norberto Barba Timothy J. Lea May 31 , 2009 ( 2009 - 05 - 31 ) ( USA ) July 6 , 2009 ( 2009 - 07 - 06 ) ( NBC ) 08004 3.97 A charming con man named Joe Gallagher ( Creighton James ) targets a lonely , single mother named Helen Bramer ( Arija Bareikis ) to try to hit an armored truck carrying millions of dollars , Bramer worked for the company of the armored truck . Detectives Nichols and Wheeler investigate when one of the con man 's partners dies weeks later in a bomb blast . Bramer and Gallagher become the prime suspects in the case when a van owner named Frank Stroup ( Domenick Lombardozzi ) is ripped off and later shot . But the detectives later learn that Bramer and Gallagher are n't the prime suspects when Bramer 's son Kevin gets abducted by Frank Stroup , and to rescue the boy , Detective Nichols has to put himself in the middle of a hostage situation . 162 7 `` Folie à Deux '' David Manson Michael S. Chernuchin June 7 , 2009 ( 2009 - 06 - 07 ) ( USA ) July 13 , 2009 ( 2009 - 07 - 13 ) ( NBC ) 08003 4.01 Detectives Goren and Eames investigate when a couple 's 2 - year - old daughter mysteriously disappears from her room during a robbery at the hotel , where her parents dined . They learn that a family member ( Lynn Redgrave ) is financially supporting the couple , while also dying of a heart condition . Glass fragments and a stolen key - card become substantial evidence which leads them to the robber , although there is no child with him . Further investigation leads Goren and Eames to receive a ransom call . However , they learn that someone relatively close to the family was taking advantage of the crime , attempting to win money over in the process . The detectives find out the parents have been giving a false description . There never was a child at the hotel . As they uncover a shocking conspiracy , Goren and Eames learn that the unstable mother ( Piper Perabo ) has been delusional about the months - ago accidental death of her daughter , prompting her husband ( Luke Kirby ) to exploit her condition in order to continue receiving financial support from his rich but childless aunt . Partially inspired by the Madeleine McCann and Caylee Anthony cases . 163 8 `` The Glory That Was ... '' Norberto Barba Robert Nathan June 14 , 2009 ( 2009 - 06 - 14 ) ( USA ) July 20 , 2009 ( 2009 - 07 - 20 ) ( NBC ) 08002 4.14 What should have been a simple meeting turns to murder , leaving Detectives Wheeler and Nichols to question an embassy , a security company , the victim 's relatives , and how it all connects to the Olympic Site Selection Committee . This episode is omitted in the DVD release of season 8 . 164 9 `` Family Values '' Jean de Segonzac Teleplay by : Walon Green Story by : Walon Green & Antoinette Stella June 21 , 2009 ( 2009 - 06 - 21 ) ( USA ) August 3 , 2009 ( 2009 - 08 - 03 ) ( NBC ) 08015 3.44 When a flier from a local Catholic high school drama production connects three murders , Detectives Goren and Eames are back on the case to understand the psychology of a religious fanatic before he claims another victim . 165 10 `` Salome in Manhattan '' `` Salome '' Steve Shill Andrew Lipsitz June 28 , 2009 ( 2009 - 06 - 28 ) ( USA ) August 10 , 2009 ( 2009 - 08 - 10 ) ( NBC ) 08006 N / A A celebrity chef 's star is on the rise as he plans the opening of a trendy restaurant with powerful partners . Yet his world is upended when his tabloid - friendly , gorgeous girlfriend and business partner is killed under mysterious circumstances . Detectives Nichols and Wheeler enter the seductive world of power and privilege and discover desperation and murder , but the more they learn about the victim and the men in her life , the more they learn about who the true killer is . 166 11 `` Lady 's Man '' Ken Girotti Michael S. Chernuchin June 28 , 2009 ( 2009 - 06 - 28 ) ( USA ) August 17 , 2009 ( 2009 - 08 - 17 ) ( NBC ) 08011 N / A Detectives Goren and Eames are back on the case to investigate the killing of a man who became famous for dodging a murder conviction because of a mishandled trial . The man spun his notoriety into a TV show but turned up dead on his birthday . Eames had worked the case of his first wife 's murder 10 years earlier . The case also involves an ADA ( Raul Esparza ) who has proven a thorn in Eames ' side more than once . 167 12 `` Passion '' Jonathan Herron Michael S. Chernuchin July 12 , 2009 ( 2009 - 07 - 12 ) ( USA ) August 24 , 2009 ( 2009 - 08 - 24 ) ( NBC ) 08012 3.47 Egocentric poet Jacob Garrety ( Will Chase ) would do anything to keep his poetry journal , `` The Village Quarterly '' , afloat . When foundation president Don McCallum shows up and announces he is cutting funding to the journal , Jacob appeals to assistant and lover Lauren to use her sexuality to change Don 's mind . Though reluctant , she agrees . While Jacob enjoys the advances of arts patron Sandra Dunbar ( Sarah Rafferty ) at a poetry reading , Lauren carries out Jacob 's wish , and winds up dead on the street . Detectives Nichols and Wheeler discover the deadly passion that exists behind the arts . 168 13 `` All In '' David Manson Teleplay by : Pamela Wechsler , Antoinette Stella , & Walon Green Story by : Pamela Wechsler July 19 , 2009 ( 2009 - 07 - 19 ) ( USA ) August 31 , 2009 ( 2009 - 08 - 31 ) ( NBC ) 08013 4.14 When poker genius Josh Snow ( Aaron Stanford ) loses $80,000 in a card game , backer and bookie Lou Cardinale ( Boris McGiver ) forces him into collections to work off the losses . Lou gives him a . 38 and a box of blanks to extract gambling debts , and sends along his mistress , Angela ( Aleksa Palladino ) , to keep an eye on the money . When Josh first collects from a guy in the local neighborhood , he shoots a blank at him . The guy gave him twenty thousand dollars and then he collects from Kip McGonagle ( Robert Leeshock ) . He fires the gun expecting a blank , but a real bullet kills Kip in the street . Detectives Goren and Eames , who know Snow from a former case ( identical historical plot elements , but different actor and character 's name , from season five 's `` Cruise to Nowhere '' ) , enter an elaborate game where they must join in the play , or be played . 169 14 `` Major Case '' Chris Zalla Andrew Lipsitz July 26 , 2009 ( 2009 - 07 - 26 ) ( USA ) August 31 , 2009 ( 2009 - 08 - 31 ) ( NBC ) 08014 4.63 A drug dealer is killed the night before she plans to leave town to live on her cousin 's farm . After Wheeler goes into labor , Eames pairs up with Nichols to investigate and find the girl 's killer . But when Nichols suspects the girl 's killer is an old friend ( Dylan Baker ) who works in the medical examiner 's office , Nichols does all he can to prove that he killed the victim , but it could cost Nichols his job in the process . Last episode to feature Julianne Nicholson ( Detective Megan Wheeler ) ; she is replaced by Kathryn Erbe ( Detective Alexandra Eames ) for the remainder of season eight . As of season nine , she is replaced by Saffron Burrows ( Detective Serena Stevens ) . 170 15 `` Alpha Dog '' Norberto Barba Walon Green August 2 , 2009 ( 2009 - 08 - 02 ) ( USA ) September 7 , 2009 ( 2009 - 09 - 07 ) ( NBC ) 08007 4.23 A hunky posterboy with a million - dollar torso has what others crave : sex appeal . When he shows up dead after a night of sex and drugs with an elusive woman , detectives Goren and Eames uncover the sexual paranoia behind the murder . 171 16 `` Revolution '' John David Coles Michael S. Chernuchin August 9 , 2009 ( 2009 - 08 - 09 ) ( USA ) September 7 , 2009 ( 2009 - 09 - 07 ) ( NBC ) 08016 4.83 A revolutionary plans the kidnapping of a powerful banking executive , but the heist goes wrong and the executive is killed . While probing the murder , Nichols and Eames must also prevent a terrorist campaign . After this episode , Ed Zuckerman and Michael S. Chernuchin leave the show as executive producers . Zuckerman returned to Law & Order as its executive producer and Chernuchin as its co-executive producer . Walon Green takes over as executive producer / show runner for all episodes .
  Fact 0.0: Episode 156, 'Playing Dead', was directed by Michael Smith.
  Fact 0.1: Episode 156, 'Playing Dead', was written by Antoinette Stella.
  Fact 0.2: Episode 156, 'Playing Dead', first aired in the USA on April 19, 2009.
  Fact 0.3: Episode 156, 'Playing Dead', aired on NBC on May 6, 2009.
  Fact 0.4: Episode 156, 'Playing Dead', has production code 08009.
  Fact 0.5: Episode 156, 'Playing Dead', had 4.57 million U.S. viewers.
  Fact 0.6: Detectives Goren and Eames investigate the shooting of Stacy Hayes-Fitzgerald and her boyfriend Rick Siebert.
  Fact 0.7: Stacy Hayes-Fitzgerald and Rick Siebert are two drug addicts who are blackmailing Stacy's stepfather, Neil Hayes-Fitzgerald.
  Fact 0.8: Neil Hayes-Fitzgerald, played by Scott Cohen, is a politician running for mayor.
  Fact 0.9: Rick was killed in the shooting.
  Fact 0.10: Stacy survived the shooting by playing dead for hours under Rick's bleeding corpse.
  Fact 0.11: Stacy was found by her mother, Josie.
  Fact 0.12: After returning home from the hospital, Stacy attempts to commit suicide.
  Fact 0.13: After seeing how Stacy reacts when Neil is around, Goren asks Stacy if she has been abused.
  Fact 0.14: Stacy denies being abused.
  Fact 0.15: Goren discovers that Stacy and her family moved to Switzerland for a year when Stacy was in high school.
  Fact 0.16: Goren realizes that Stacy's younger sister Sophie is actually Stacy's daughter by Neil.
  Fact 0.17: While questioning Neil and his mother, Camille (played by Kathy Baker), it is revealed that Camille had Rick killed.
  Fact 0.18: Camille had Rick killed because Rick was threatening to expose Neil's family scandal, which would thwart Neil's mayoral bid.
  Fact 0.19: Episode 157, 'Rock Star', was directed by Bill D'Elia.
  Fact 0.20: Episode 157, 'Rock Star', was written by Ed Zuckerman.
  Fact 0.21: Episode 157, 'Rock Star', first aired in the USA on April 26, 2009.
  Fact 0.22: Episode 157, 'Rock Star', aired on NBC on May 13, 2009.
  Fact 0.23: Episode 157, 'Rock Star', has production code 08008.
  Fact 0.24: Episode 157, 'Rock Star', had 4.10 million U.S. viewers.
  Fact 0.25: Detective Wheeler and her new partner, Detective Zack Nichols, investigate the stabbing of an artist.
  Fact 0.26: The artist was found in a neighborhood rife with ethnic tensions.
  Fact 0.27: Episode 158, 'Identity Crisis', was directed by Michael Smith.
  Fact 0.28: Episode 158, 'Identity Crisis', was written by Pamela Wechsler.
  Fact 0.29: Episode 158, 'Identity Crisis', first aired in the USA on May 3, 2009.
  Fact 0.30: Episode 158, 'Identity Crisis', aired on NBC on May 20, 2009.
  Fact 0.31: Episode 158, 'Identity Crisis', has production code 08005.
  Fact 0.32: Episode 158, 'Identity Crisis', had 3.14 million U.S. viewers.
  Fact 0.33: Two young brothers live with their schizophrenic mother, who dies in the bathtub by electrocution.
  Fact 0.34: The brothers are questioned about the turn of events.
  Fact 0.35: The younger brother, Anthony, tells police that he saw his brother Tommy push the electric heater into the tub.
  Fact 0.36: The two brothers are separated and put into foster care.
  Fact 0.37: Twenty years later, Anthony reappears in Tommy's life.
  Fact 0.38: Tommy responds by shooting Anthony.
  Fact 0.39: Detectives Goren and Eames are brought in to investigate the murder.
  Fact 0.40: Rodgers tells Goren and Eames that the victim, Anthony, was dying from lymphoma.
  Fact 0.41: Over the years, Tommy (played by Sam Trammell) has been living a mysterious life.
  Fact 0.42: Tommy pretends that he is a graduate of Princeton University and takes on false identities.
  Fact 0.43: Tommy rents a house on Nantucket under the name Tyler Chisholm.
  Fact 0.44: The owner's daughter takes a liking to Tommy.
  Fact 0.45: The owner is suspicious and runs a background credit check on 'Tyler'.
  Fact 0.46: The credit check is reported to the detectives.
  Fact 0.47: Tyler Chisholm was one of the names noted when interviewing people at the Princeton Eating Club.
  Fact 0.48: The detectives travel to Nantucket, where they find Tommy and take him into custody.
  Fact 0.49: Back in New York, Eames questions the owner's daughter and asks if there was anything strange or out of the ordinary that she could recall.
  Fact 0.50: The owner's daughter tells Eames that she remembers Tommy throwing something into the water and staring at it.
  Fact 0.51: Goren questions Tommy and reveals that Anthony did not return to bring back old memories and haunt Tommy.
  Fact 0.52: Goren reveals that Anthony returned to make amends because of Anthony's imminent death.
  Fact 0.53: Episode 159, 'In Treatment', was directed by Jean de Segonzac.
  Fact 0.54: Episode 159, 'In Treatment', was written by Timothy J. Lea.
  Fact 0.55: Episode 159, 'In Treatment', first aired in the USA on May 10, 2009.
  Fact 0.56: Episode 159, 'In Treatment', aired on NBC on May 27, 2009.
  Fact 0.57: Episode 159, 'In Treatment', has production code 08010.
  Fact 0.58: Episode 159, 'In Treatment', had 3.14 million U.S. viewers.
  Fact 0.59: Detectives Nichols and Wheeler investigate the murder of a Wall Street executive who is murdered during a gala.
  Fact 0.60: Nichols believes that the Wall Street executive's company is more involved with the case than the company has admitted to the police.
  Fact 0.61: During the investigation, the detectives discover that news of a falling stock is tied to this murder.
  Fact 0.62: The falling stock plunged more after news of a fraud investigation.
  Fact 0.63: The investigation leads the detectives to a treatment clinic.
  Fact 0.64: Their prime suspect is under the care of a controlling psychiatrist (played by Dennis Boutsikaris).
  Fact 0.65: Episode 160, 'Faithfully', is season 5 episode 5.
  Fact 0.66: Episode 160, 'Faithfully', was directed by Jean de Segonzac.
  Fact 0.67: Episode 160, 'Faithfully', was written by Antoinette Stella.
  Fact 0.68: Episode 160, 'Faithfully', first aired in the USA on May 17, 2009.
  Fact 0.69: Episode 160, 'Faithfully', aired on NBC on June 29, 2009.
  Fact 0.70: Episode 160, 'Faithfully', has production code 08001.
  Fact 0.71: Episode 160, 'Faithfully', had 3.70 million U.S. viewers.
  Fact 0.72: A devout celebrity doctor is murdered.
  Fact 0.73: Goren and Eames enter the unexpectedly steamy world behind the pulpit.
  Fact 0.74: Episode 161, 'Astoria Helen', is season 6 episode 6.
  Fact 0.75: Episode 161, 'Astoria Helen', was directed by Norberto Barba.
  Fact 0.76: Episode 161, 'Astoria Helen', was written by Timothy J. Lea.
  Fact 0.77: Episode 161, 'Astoria Helen', first aired in the USA on May 31, 2009.
  Fact 0.78: Episode 161, 'Astoria Helen', aired on NBC on July 6, 2009.
  Fact 0.79: Episode 161, 'Astoria Helen', has production code 08004.
  Fact 0.80: Episode 161, 'Astoria Helen', had 3.97 million U.S. viewers.
  Fact 0.81: A charming con man named Joe Gallagher (played by Creighton James) targets a lonely, single mother named Helen Bramer (played by Arija Bareikis).
  Fact 0.82: Joe Gallagher targets Helen Bramer to try to hit an armored truck carrying millions of dollars.
  Fact 0.83: Helen Bramer worked for the company of the armored truck.
  Fact 0.84: Detectives Nichols and Wheeler investigate when one of the con man's partners dies weeks later in a bomb blast.
  Fact 0.85: Helen Bramer and Joe Gallagher become the prime suspects when a van owner named Frank Stroup (played by Domenick Lombardozzi) is ripped off and later shot.
  Fact 0.86: The detectives later learn that Helen Bramer and Joe Gallagher are not the prime suspects when Helen Bramer's son Kevin gets abducted by Frank Stroup.
  Fact 0.87: To rescue the boy, Detective Nichols has to put himself in the middle of a hostage situation.
  Fact 0.88: Episode 162, 'Folie a Deux', is season 7 episode 7.
  Fact 0.89: Episode 162, 'Folie a Deux', was directed by David Manson.
  Fact 0.90: Episode 162, 'Folie a Deux', was written by Michael S. Chernuchin.
  Fact 0.91: Episode 162, 'Folie a Deux', first aired in the USA on June 7, 2009.
  Fact 0.92: Episode 162, 'Folie a Deux', aired on NBC on July 13, 2009.
  Fact 0.93: Episode 162, 'Folie a Deux', has production code 08003.
  Fact 0.94: Episode 162, 'Folie a Deux', had 4.01 million U.S. viewers.
  Fact 0.95: Detectives Goren and Eames investigate when a couple's 2-year-old daughter mysteriously disappears from her room during a robbery at the hotel where her parents dined.
  Fact 0.96: The couple is financially supported by a family member (played by Lynn Redgrave), who is also dying of a heart condition.
  Fact 0.97: Glass fragments and a stolen key-card become substantial evidence that leads the detectives to the robber, although there is no child with him.
  Fact 0.98: Goren and Eames receive a ransom call.
  Fact 0.99: They learn that someone relatively close to the family was taking advantage of the crime, attempting to win money in the process.
  Fact 0.100: The detectives find out the parents have been giving a false description.
  Fact 0.101: There never was a child at the hotel.
  Fact 0.102: The unstable mother (played by Piper Perabo) has been delusional about the months-ago accidental death of her daughter.
  Fact 0.103: The husband (played by Luke Kirby) exploits his wife's condition to continue receiving financial support from his rich but childless aunt.
  Fact 0.104: The episode is partially inspired by the Madeleine McCann and Caylee Anthony cases.
  Fact 0.105: Episode 163, 'The Glory That Was ...', is season 8 episode 8.
  Fact 0.106: Episode 163, 'The Glory That Was ...', was directed by Norberto Barba.
  Fact 0.107: Episode 163, 'The Glory That Was ...', was written by Robert Nathan.
  Fact 0.108: Episode 163, 'The Glory That Was ...', first aired in the USA on June 14, 2009.
  Fact 0.109: Episode 163, 'The Glory That Was ...', aired on NBC on July 20, 2009.
  Fact 0.110: Episode 163, 'The Glory That Was ...', has production code 08002.
  Fact 0.111: Episode 163, 'The Glory That Was ...', had 4.14 million U.S. viewers.
  Fact 0.112: What should have been a simple meeting turns to murder.
  Fact 0.113: Detectives Wheeler and Nichols question an embassy, a security company, the victim's relatives, and how it all connects to the Olympic Site Selection Committee.
  Fact 0.114: Episode 163, 'The Glory That Was ...', is omitted in the DVD release of season 8.
  Fact 0.115: Episode 164, 'Family Values', is season 9 episode 9.
  Fact 0.116: Episode 164, 'Family Values', was directed by Jean de Segonzac.
  Fact 0.117: Episode 164, 'Family Values', has a teleplay by Walon Green.
  Fact 0.118: Episode 164, 'Family Values', has a story by Walon Green and Antoinette Stella.
  Fact 0.119: Episode 164, 'Family Values', first aired in the USA on June 21, 2009.
  Fact 0.120: Episode 164, 'Family Values', aired on NBC on August 3, 2009.
  Fact 0.121: Episode 164, 'Family Values', has production code 08015.
  Fact 0.122: Episode 164, 'Family Values', had 3.44 million U.S. viewers.
  Fact 0.123: When a flier from a local Catholic high school drama production connects three murders, Detectives Goren and Eames are back on the case.
  Fact 0.124: Goren and Eames want to understand the psychology of a religious fanatic before he claims another victim.
  Fact 0.125: Episode 165, 'Salome in Manhattan', is season 10 episode 10.
  Fact 0.126: Episode 165 is also listed under the title 'Salome'.
  Fact 0.127: Episode 165, 'Salome in Manhattan', was directed by Steve Shill.
  Fact 0.128: Episode 165, 'Salome in Manhattan', was written by Andrew Lipsitz.
  Fact 0.129: Episode 165, 'Salome in Manhattan', first aired in the USA on June 28, 2009.
  Fact 0.130: Episode 165, 'Salome in Manhattan', aired on NBC on August 10, 2009.
  Fact 0.131: Episode 165, 'Salome in Manhattan', has production code 08006.
  Fact 0.132: Episode 165, 'Salome in Manhattan', has no U.S. viewer figure (N/A).
  Fact 0.133: A celebrity chef's star is on the rise as he plans the opening of a trendy restaurant with powerful partners.
  Fact 0.134: The chef's tabloid-friendly, gorgeous girlfriend and business partner is killed under mysterious circumstances.
  Fact 0.135: Detectives Nichols and Wheeler enter the seductive world of power and privilege.
  Fact 0.136: Detectives Nichols and Wheeler discover desperation and murder.
  Fact 0.137: The more the detectives learn about the victim and the men in her life, the more they learn about who the true killer is.
  Fact 0.138: Episode 166, 'Lady's Man', is season 11 episode 11.
  Fact 0.139: Episode 166, 'Lady's Man', was directed by Ken Girotti.
  Fact 0.140: Episode 166, 'Lady's Man', was written by Michael S. Chernuchin.
  Fact 0.141: Episode 166, 'Lady's Man', first aired in the USA on June 28, 2009.
  Fact 0.142: Episode 166, 'Lady's Man', aired on NBC on August 17, 2009.
  Fact 0.143: Episode 166, 'Lady's Man', has production code 08011.
  Fact 0.144: Episode 166, 'Lady's Man', has no U.S. viewer figure (N/A).
  Fact 0.145: Detectives Goren and Eames investigate the killing of a man who became famous for dodging a murder conviction because of a mishandled trial.
  Fact 0.146: The man spun his notoriety into a TV show but turned up dead on his birthday.
  Fact 0.147: Eames had worked the case of his first wife's murder 10 years earlier.
  Fact 0.148: The case also involves an ADA (played by Raul Esparza) who has proven a thorn in Eames' side more than once.
  Fact 0.149: Episode 167, 'Passion', is season 12 episode 12.
  Fact 0.150: Episode 167, 'Passion', was directed by Jonathan Herron.
  Fact 0.151: Episode 167, 'Passion', was written by Michael S. Chernuchin.
  Fact 0.152: Episode 167, 'Passion', first aired in the USA on July 12, 2009.
  Fact 0.153: Episode 167, 'Passion', aired on NBC on August 24, 2009.
  Fact 0.154: Episode 167, 'Passion', has production code 08012.
  Fact 0.155: Episode 167, 'Passion', had 3.47 million U.S. viewers.
  Fact 0.156: Egocentric poet Jacob Garrety (played by Will Chase) would do anything to keep his poetry journal, 'The Village Quarterly', afloat.
  Fact 0.157: Foundation president Don McCallum announces he is cutting funding to the journal.
  Fact 0.158: Jacob appeals to his assistant and lover Lauren to use her sexuality to change Don McCallum's mind.
  Fact 0.159: Lauren reluctantly agrees to use her sexuality to change Don McCallum's mind.
  Fact 0.160: While Jacob enjoys the advances of arts patron Sandra Dunbar (played by Sarah Rafferty) at a poetry reading, Lauren carries out Jacob's wish.
  Fact 0.161: Lauren winds up dead on the street.
  Fact 0.162: Detectives Nichols and Wheeler discover the deadly passion that exists behind the arts.
  Fact 0.163: Episode 168, 'All In', is season 13 episode 13.
  Fact 0.164: Episode 168, 'All In', was directed by David Manson.
  Fact 0.165: Episode 168, 'All In', has a teleplay by Pamela Wechsler, Antoinette Stella, and Walon Green.
  Fact 0.166: Episode 168, 'All In', has a story by Pamela Wechsler.
  Fact 0.167: Episode 168, 'All In', first aired in the USA on July 19, 2009.
  Fact 0.168: Episode 168, 'All In', aired on NBC on August 31, 2009.
  Fact 0.169: Episode 168, 'All In', has production code 08013.
  Fact 0.170: Episode 168, 'All In', had 4.14 million U.S. viewers.
  Fact 0.171: When poker genius Josh Snow (played by Aaron Stanford) loses $80,000 in a card game, backer and bookie Lou Cardinale (played by Boris McGiver) forces Josh Snow into collections to work off the losses.
  Fact 0.172: Lou Cardinale gives Josh Snow a .38 and a box of blanks to extract gambling debts.
  Fact 0.173: Lou Cardinale sends along his mistress, Angela (played by Aleksa Palladino), to keep an eye on the money.
  Fact 0.174: When Josh Snow first collects from a guy in the local neighborhood, he shoots a blank at him.
  Fact 0.175: The guy gave Josh Snow twenty thousand dollars.
  Fact 0.176: Josh Snow then collects from Kip McGonagle (played by Robert Leeshock).
  Fact 0.177: Josh Snow fires the gun expecting a blank, but a real bullet kills Kip McGonagle in the street.
  Fact 0.178: Detectives Goren and Eames know Josh Snow from a former case.
  Fact 0.179: The former case is identical in historical plot elements to this episode but has a different actor and character name, from season five's 'Cruise to Nowhere'.
  Fact 0.180: Goren and Eames enter an elaborate game where they must join in the play, or be played.
  Fact 0.181: Episode 169, 'Major Case', is season 14 episode 14.
  Fact 0.182: Episode 169, 'Major Case', was directed by Chris Zalla.
  Fact 0.183: Episode 169, 'Major Case', was written by Andrew Lipsitz.
  Fact 0.184: Episode 169, 'Major Case', first aired in the USA on July 26, 2009.
  Fact 0.185: Episode 169, 'Major Case', aired on NBC on August 31, 2009.
  Fact 0.186: Episode 169, 'Major Case', has production code 08014.
  Fact 0.187: Episode 169, 'Major Case', had 4.63 million U.S. viewers.
  Fact 0.188: A drug dealer is killed the night before she plans to leave town to live on her cousin's farm.
  Fact 0.189: After Detective Megan Wheeler goes into labor, Detective Eames pairs up with Detective Nichols to investigate and find the girl's killer.
  Fact 0.190: Nichols suspects the girl's killer is an old friend (played by Dylan Baker) who works in the medical examiner's office.
  Fact 0.191: Nichols does all he can to prove that the old friend killed the victim, but it could cost Nichols his job in the process.
  Fact 0.192: Episode 169, 'Major Case', is the last episode to feature Julianne Nicholson as Detective Megan Wheeler.
  Fact 0.193: Detective Megan Wheeler is replaced by Kathryn Erbe (Detective Alexandra Eames) for the remainder of season eight.
  Fact 0.194: As of season nine, Detective Megan Wheeler is replaced by Saffron Burrows (Detective Serena Stevens).
  Fact 0.195: Episode 170, 'Alpha Dog', is season 15 episode 15.
  Fact 0.196: Episode 170, 'Alpha Dog', was directed by Norberto Barba.
  Fact 0.197: Episode 170, 'Alpha Dog', was written by Walon Green.
  Fact 0.198: Episode 170, 'Alpha Dog', first aired in the USA on August 2, 2009.
  Fact 0.199: Episode 170, 'Alpha Dog', aired on NBC on September 7, 2009.
  Fact 0.200: Episode 170, 'Alpha Dog', has production code 08007.
  Fact 0.201: Episode 170, 'Alpha Dog', had 4.23 million U.S. viewers.
  Fact 0.202: A hunky posterboy with a million-dollar torso has what others crave: sex appeal.
  Fact 0.203: When the posterboy shows up dead after a night of sex and drugs with an elusive woman, detectives Goren and Eames uncover the sexual paranoia behind the murder.
  Fact 0.204: Episode 171, 'Revolution', is season 16 episode 16.
  Fact 0.205: Episode 171, 'Revolution', was directed by John David Coles.
  Fact 0.206: Episode 171, 'Revolution', was written by Michael S. Chernuchin.
  Fact 0.207: Episode 171, 'Revolution', first aired in the USA on August 9, 2009.
  Fact 0.208: Episode 171, 'Revolution', aired on NBC on September 7, 2009.
  Fact 0.209: Episode 171, 'Revolution', has production code 08016.
  Fact 0.210: Episode 171, 'Revolution', had 4.83 million U.S. viewers.
  Fact 0.211: A revolutionary plans the kidnapping of a powerful banking executive.
  Fact 0.212: The heist goes wrong and the banking executive is killed.
  Fact 0.213: While probing the murder, Nichols and Eames must also prevent a terrorist campaign.
  Fact 0.214: After Episode 171, 'Revolution', Ed Zuckerman and Michael S. Chernuchin leave the show as executive producers.
  Fact 0.215: Ed Zuckerman returned to Law & Order as its executive producer.
  Fact 0.216: Michael S. Chernuchin returned to Law & Order as its co-executive producer.
  Fact 0.217: Walon Green takes over as executive producer and show runner for all episodes.

Retrieved items:
<item 1>
Law & Order: Criminal Intent (season 8)
Detectives Nichols and Wheeler discover the deadly passion that exists behind the arts . 168 13 `` All In '' David Manson Teleplay by : Pamela Wechsler ,
Antoinette Stella , & Walon Green Story by : Pamela Wechsler July 19 , 2009 ( 2009 - 07 - 19 ) ( USA ) August 31 , 2009 ( 2009 - 08 - 31 ) ( NBC ) 08013 4.14
When poker genius Josh Snow ( Aaron Stanford ) loses $80,000 in a card game , backer and bookie Lou Cardinale ( Boris McGiver ) forces him into collections to
work off the losses . Lou gives him a . 38 and a box of blanks to extract gambling debts , and sends along his mistress , Angela ( Aleksa Palladino ) , to keep
an eye on the money . When Josh first collects from a guy in the local neighborhood , he shoots a blank at him . The guy gave him twenty thousand dollars and
then he collects from Kip McGonagle ( Robert Leeshock ) .
</item 1>

<item 2>
Law & Order: Criminal Intent (season 8)
Production for season eight began at the end of the summer of 2008 , shooting on location in and around New York City using local color . The main set of One
Police Plaza is located at Pier 62 , Chelsea Piers , Manhattan . Following the departure of Warren Leight , who served as show runner , executive producer , and
head writer in seasons six and seven , it was announced in July 2008 that Walon Green and Robert Nathan would share Leight 's role for the forthcoming eighth
season , handling eight episodes each ; however , after making two episodes , Nathan was replaced by Law & Order executive producer Ed Zuckerman . Michael
Chernuchin co-executive produces Green 's episodes , and Tim Lea co-executive produces Zuckerman 's episodes . Wolf and Peter Jankowski are also credited as
executive producers , as with all other Law & Order series . Other executive producers on the series are Norberto Barba , Diana Son , Julie Martin , and Arthur
W. Forney . Charlie Rubin is credited as the supervising producer , and Balcer , Eric Overmyer , and Siobhan Byrne O'Connor are consulting producers .
</item 2>

<item 3>
Law & Order: Criminal Intent (season 8)
This episode is omitted in the DVD release of season 8 . 164 9 `` Family Values '' Jean de Segonzac Teleplay by : Walon Green Story by : Walon Green &
Antoinette Stella June 21 , 2009 ( 2009 - 06 - 21 ) ( USA ) August 3 , 2009 ( 2009 - 08 - 03 ) ( NBC ) 08015 3.44 When a flier from a local Catholic high school
drama production connects three murders , Detectives Goren and Eames are back on the case to understand the psychology of a religious fanatic before he claims
another victim . 165 10 `` Salome in Manhattan '' `` Salome '' Steve Shill Andrew Lipsitz June 28 , 2009 ( 2009 - 06 - 28 ) ( USA ) August 10 , 2009 ( 2009 - 08
- 10 ) ( NBC ) 08006 N / A A celebrity chef 's star is on the rise as he plans the opening of a trendy restaurant with powerful partners .
</item 3>

<item 4>
Law & Order: Criminal Intent (season 8)
He fires the gun expecting a blank , but a real bullet kills Kip in the street . Detectives Goren and Eames , who know Snow from a former case ( identical
historical plot elements , but different actor and character 's name , from season five 's `` Cruise to Nowhere '' ) , enter an elaborate game where they must
join in the play , or be played . 169 14 `` Major Case '' Chris Zalla Andrew Lipsitz July 26 , 2009 ( 2009 - 07 - 26 ) ( USA ) August 31 , 2009 ( 2009 - 08 - 31
) ( NBC ) 08014 4.63 A drug dealer is killed the night before she plans to leave town to live on her cousin 's farm . After Wheeler goes into labor , Eames
pairs up with Nichols to investigate and find the girl 's killer . But when Nichols suspects the girl 's killer is an old friend ( Dylan Baker ) who works in
the medical examiner 's office , Nichols does all he can to prove that he killed the victim , but it could cost Nichols his job in the process .
</item 4>

<item 5>
Law & Order: Criminal Intent (season 8)
It is the second spin - off of the long - running crime drama Law & Order , and was created by Dick Wolf and René Balcer . Law & Order : Criminal Intent follows
the New York City Police Department 's Major Case Squad , which investigates high - profile murder cases . Season eight starred Vincent D'Onofrio as Detective
Robert Goren , Kathryn Erbe as Detective Alexandra Eames , Julianne Nicholson as Detective Megan Wheeler , and Eric Bogosian as Captain Danny Ross . Jeff
Goldblum joined the cast as Detective Zack Nichols . The season was executive produced by the following teams : Walon Green and Michael Chernuchin ; Ed
Zuckerman and Tim Lea ; Dick Wolf and Peter Jankowski ; and Norberto Barba , Diana Son , Julie Martin , and Arthur W. Forney . Contents ( hide ) 1 Production 2
Cast 3 Distribution 4 Reception 5 Episodes 6 References Production ( edit ) Law & Order : Criminal Intent is the third series in the crime drama Law & Order
franchise , which was created by Dick Wolf in 1990 .
</item 5>

<item 6>
Law & Order: Criminal Intent (season 8)
It was developed by Wolf and René Balcer , who began working on the original Law & Order series during its first season . Law & Order : Criminal Intent is a
police procedural crime drama that follows a distinct division of the New York City Police Department : the Major Case Squad , and its investigations into high
- profile murder cases , such as those involving VIPs , local government officials and employees , the financial industry , and the art world . Unlike the other
series in the Law & Order franchise , Law & Order : Criminal Intent gives significant attention to the actions and motives of the criminals , rather than
primarily focusing on the police investigation and trial prosecution . Episodes do not usually contain trials , and often end in confessions rather than plea
bargains or verdicts . Pier 62 , at Chelsea Piers , Manhattan contains the set used to depict One Police Plaza , the real headquarters of the NYPD . USA Network
made a sixteen - episode order for season eight on May 22 , 2008 , down from the twenty - two episodes of season seven .
</item 6>

<item 7>
Law & Order: Criminal Intent (season 8)
The owner is suspicious and runs a background credit check on `` Tyler . '' The credit check is reported to the detectives , as Tyler Chisholm was one of the
names noted when interviewing people at the Princeton Eating Club . They travel to Nantucket , where they find Tommy and take him into custody . Back in New
York , Eames questions the owner 's daughter and asks if there was anything strange or out of the ordinary that she could recall . She tells Eames that she
remembers Tommy throwing something into the water and staring at it . Goren then questions Tommy and reveals that Anthony did not return to bring back old
memories and haunt Tommy , but to make amends because of his imminent death . 159 `` In Treatment '' Jean de Segonzac Timothy J. Lea May 10 , 2009 ( 2009 - 05 -
10 ) ( USA ) May 27 , 2009 ( 2009 - 05 - 27 ) ( NBC ) 08010 3.14 Detectives Nichols and Wheeler investigate the murder of a Wall Street executive who is
murdered during a gala .
</item 7>

<item 8>
Law & Order: Criminal Intent (season 8)
Nichols believes that his company is more involved with the case than they have admitted to the police . During the investigation the detectives discover that
news of a falling stock , which plunged more after news of a fraud investigation , is tied to this murder . However , their investigation leads them to a
treatment clinic , where their prime suspect is under the care of a controlling psychiatrist ( Dennis Boutsikaris ) . 160 5 `` Faithfully '' Jean de Segonzac
Antoinette Stella May 17 , 2009 ( 2009 - 05 - 17 ) ( USA ) June 29 , 2009 ( 2009 - 06 - 29 ) ( NBC ) 08001 3.70 When a devout celebrity doctor is murdered ,
Goren and Eames enter the unexpectedly steamy world behind the pulpit .
</item 8>

<item 9>
Law & Order: Criminal Intent (season 8)
The same deal continues to run for season eight ; NBC began airing episodes from June 3 , 2009 . The day following its broadcast on US television , each episode
was available to purchase and download at the iTunes Store and Amazon Video on Demand ; however , unlike most other NBC and USA Network series , they were not
streamed on USA Network 's website or Hulu , which was co-owned by NBC Universal , USA Network 's parent company . Reception ( edit ) Critical interest in
season eight focused on the arrival of Jeff Goldblum as Detective Zack Nichols . Ginia Bellafante of The New York Times wrote , `` ( Nichols ) is better suited
to Mr. Goldblum 's sensibility than the hallucinating detective he played on the short - lived series Raines , on which he was required to do too much feeling .
'' She continued , `` Goldblum 's initial scene has the effect of a star 's first walk - on in a stage play : you feel moved to applause ... you trust him to
break through the show 's melodramatic solemnity ; he signals a kind of first - aid relief . ''
</item 9>

<item 10>
Law & Order: Criminal Intent (season 8)
171 16 `` Revolution '' John David Coles Michael S. Chernuchin August 9 , 2009 ( 2009 - 08 - 09 ) ( USA ) September 7 , 2009 ( 2009 - 09 - 07 ) ( NBC ) 08016
4.83 A revolutionary plans the kidnapping of a powerful banking executive , but the heist goes wrong and the executive is killed . While probing the murder ,
Nichols and Eames must also prevent a terrorist campaign . After this episode , Ed Zuckerman and Michael S. Chernuchin leave the show as executive producers .
Zuckerman returned to Law & Order as its executive producer and Chernuchin as its co-executive producer . Walon Green takes over as executive producer / show
runner for all episodes . Preceded by Season Seven List of Law & Order : Criminal Intent episodes Succeeded by Season Nine References ( edit ) Jump up ^
Littleton , Cynthia ( September 6 , 2000 ) . `` ' Law & Order ' Makes Case For Second Spinoff '' . The Hollywood Reporter . Retrieved April 26 , 2009 .
</item 10>

<item 11>
Law & Order: Criminal Intent (season 8)
Jump up ^ Battaglio , Stephen ( March 12 , 2009 ) . `` Summer TV Shows on NBC : Criminal Intent Is Back ; The Philanthropist Arrives '' . TV Guide . Retrieved
April 26 , 2009 . Jump up ^ `` Law & Order : Criminal Intent Season 8 '' . iTunes Store . Retrieved March 2 , 2009 . Jump up ^ `` Law & Order : Criminal Intent
: Video on Demand '' . Amazon.com . Retrieved March 2 , 2009 . Jump up ^ Bellafante , Ginia ( April 24 , 2009 ) . `` Back on the Beat , With a High Q Rating ''
. New York Times . p . C25 . Retrieved April 27 , 2009 . Jump up ^ Lowry , Brian ( April 21 , 2009 ) . `` Law & Order : Criminal Intent Review '' . Variety .
Retrieved April 27 , 2009 . Jump up ^ Bierly , Mandi ( April 27 , 2009 ) .
</item 11>

<item 12>
Law & Order: Criminal Intent (season 8)
Eames had worked the case of his first wife 's murder 10 years earlier . The case also involves an ADA ( Raul Esparza ) who has proven a thorn in Eames ' side
more than once . 167 12 `` Passion '' Jonathan Herron Michael S. Chernuchin July 12 , 2009 ( 2009 - 07 - 12 ) ( USA ) August 24 , 2009 ( 2009 - 08 - 24 ) ( NBC
) 08012 3.47 Egocentric poet Jacob Garrety ( Will Chase ) would do anything to keep his poetry journal , `` The Village Quarterly '' , afloat . When foundation
president Don McCallum shows up and announces he is cutting funding to the journal , Jacob appeals to assistant and lover Lauren to use her sexuality to change
Don 's mind . Though reluctant , she agrees . While Jacob enjoys the advances of arts patron Sandra Dunbar ( Sarah Rafferty ) at a poetry reading , Lauren
carries out Jacob 's wish , and winds up dead on the street . Detectives Nichols and Wheeler discover the deadly passion that exists behind the arts .
</item 12>

<item 13>
Law & Order: Criminal Intent (season 8)
`` She was just feeling her new partner out , which is why she did nothing ? '' `` Playing Dead , '' the season 's first episode featuring Detectives Goren and
Eames , had 4.578 million viewers , over 400,000 more viewers than the following episode , which was Goldblum 's premiere . For the remainder of the season ,
however , episodes featuring Goldblum and Nicholson were watched by more viewers than the episodes featuring D'Onofrio and Erbe , although the viewing figures
for all episodes continued to drop over the following weeks . The May 10 episode was watched by 3.14 million viewers and placed outside the top twenty cable
network television shows for the week , although eight programs that did place inside the top twenty were NBA Playoff matches . Subsequent episodes were watched
by 3.709 million viewers and 4.012 million viewers , but the June 7 episode saw the figures begin to climb . `` The Glory That Was ... , '' which aired on June
14 , was the second - highest - rated cable television program for that night .
</item 13>

<item 14>
Law & Order: Criminal Intent (season 8)
'' `` Family Values '' `` Major Case '' `` Revolution '' `` Loyalty '' `` To the Boy in the Blue Knit Cap '' See also Episodes Cast Video game Law & Order
franchise Retrieved from `` https://en.wikipedia.org/w/index.php?title=Law_%26_Order:_Criminal_Intent_(season_8)&oldid=815988037 '' Categories : Law & Order :
Criminal Intent episodes 2009 American television seasons Hidden categories : Pages using citations with accessdate and no URL CS1 maint : Unfit url All
articles with dead external links Articles with dead external links from December 2017 Articles with permanently dead external links Pages using deprecated
image syntax Infobox television season articles that use the season name parameter Talk Contents About Wikipedia Wikiquote Français Italiano Nederlands
Srpskohrvatski / српскохрватски Edit links This page was last edited on 18 December 2017 , at 14 : 29 . Text is available under the Creative Commons Attribution
- ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy .
</item 14>

<item 15>
Law & Order: Criminal Intent (season 8)
TV By the Numbers . Retrieved June 1 , 2011 . Jump up ^ Seidman , Robert ( August 11 , 2009 ) . `` Most Watched week ever for USA '' . TV By the Numbers .
Retrieved June 1 , 2011 . ( hide ) Law & Order : Criminal Intent Characters Police Alexandra Eames Mike Logan Zack Nichols Robert Goren G. Lynn Bishop Carolyn
Barek Megan Wheeler Captain James Deakins Captain Danny Ross Other characters Ron Carver Elizabeth Rodgers Seasons 5 6 7 8 9 10 Notable episodes `` One '' ``
The Good Doctor '' `` Suite Sorrow '' `` Graansha '' `` Happy Family '' `` Stress Position '' `` Weeping Willow '' `` 30 '' `` Amends '' `` Seeds '' ``
Untethered '' `` Senseless '' `` Purgatory '' `` Contract '' `` Assassin '' `` Last Rites '' `` Frame '' `` Rock Star '' `` Faithfully '' `` The Glory That Was
.
</item 15>

<item 16>
Law & Order: Criminal Intent (season 8)
There never was a child at the hotel . As they uncover a shocking conspiracy , Goren and Eames learn that the unstable mother ( Piper Perabo ) has been
delusional about the months - ago accidental death of her daughter , prompting her husband ( Luke Kirby ) to exploit her condition in order to continue
receiving financial support from his rich but childless aunt . Partially inspired by the Madeleine McCann and Caylee Anthony cases . 163 8 `` The Glory That Was
... '' Norberto Barba Robert Nathan June 14 , 2009 ( 2009 - 06 - 14 ) ( USA ) July 20 , 2009 ( 2009 - 07 - 20 ) ( NBC ) 08002 4.14 What should have been a
simple meeting turns to murder , leaving Detectives Wheeler and Nichols to question an embassy , a security company , the victim 's relatives , and how it all
connects to the Olympic Site Selection Committee . This episode is omitted in the DVD release of season 8 .
</item 16>

<item 17>
Law & Order: Criminal Intent (season 8)
Law & Order : Criminal Intent ( season 8 ) - wikipedia Law & Order : Criminal Intent ( season 8 ) Jump to : navigation , search Law & Order : Criminal Intent (
season 8 ) Season 8 U.S. DVD cover Country of origin United States No. of episodes 16 Release Original network USA Network Original release April 19 ( 2009 - 04
- 19 ) -- August 9 , 2009 ( 2009 - 08 - 09 ) Season chronology ← Previous Season 7 Next → Season 9 List of Law & Order : Criminal Intent episodes The eighth
season of Law & Order : Criminal Intent premiered on the USA Network in the United States on April 19 , 2009 . It consisted of sixteen episodes , and concluded
on August 9 , 2009 . The day following each episode 's broadcast on television , they are made available to purchase and download from the iTunes Store . Law &
Order : Criminal Intent is an American police procedural television series set and filmed in New York City .
</item 17>

<item 18>
Law & Order: Criminal Intent (season 8)
in season Title Directed by Written by Original air date Production code U.S. viewers ( millions ) 156 `` Playing Dead '' Michael Smith Antoinette Stella April
19 , 2009 ( 2009 - 04 - 19 ) ( USA ) May 6 , 2009 ( 2009 - 05 - 06 ) ( NBC ) 08009 4.57 Detectives Goren and Eames investigate the shooting of Stacy Hayes -
Fitzgerald and her boyfriend Rick Siebert , two drug addicts who are blackmailing Stacy 's stepfather , Neil Hayes - Fitzgerald ( Scott Cohen ) , a politician
running for mayor . Rick was killed in the shooting , but Stacy survived by playing dead for hours under his bleeding corpse until they were found by Stacy 's
mother , Josie . After returning home from the hospital , Stacy attempts to commit suicide . After seeing how she reacts when Neil is around , Goren asks Stacy
if she has been abused , but she denies it .
</item 18>

<item 19>
Law & Order: Criminal Intent (season 8)
Goren discovers that Stacy and her family moved to Switzerland for a year when she was in high school , and realizes that Stacy 's younger sister Sophie is
actually her daughter by Neil . While questioning Neil and his mother , Camille ( Kathy Baker ) , it is revealed that she had Rick killed because he was
threatening to expose Neil 's family scandal , thwarting his mayoral bid . 157 `` Rock Star '' Bill D'Elia Ed Zuckerman April 26 , 2009 ( 2009 - 04 - 26 ) ( USA
) May 13 , 2009 ( 2009 - 05 - 13 ) ( NBC ) 08008 4.10 Detective Wheeler and her new partner , Detective Zack Nichols , investigate the stabbing of an artist ,
who was found in a neighborhood rife with ethnic tensions .
</item 19>

<item 20>
Law & Order: Criminal Intent (season 8)
161 6 `` Astoria Helen '' Norberto Barba Timothy J. Lea May 31 , 2009 ( 2009 - 05 - 31 ) ( USA ) July 6 , 2009 ( 2009 - 07 - 06 ) ( NBC ) 08004 3.97 A charming
con man named Joe Gallagher ( Creighton James ) targets a lonely , single mother named Helen Bramer ( Arija Bareikis ) to try to hit an armored truck carrying
millions of dollars , Bramer worked for the company of the armored truck . Detectives Nichols and Wheeler investigate when one of the con man 's partners dies
weeks later in a bomb blast . Bramer and Gallagher become the prime suspects in the case when a van owner named Frank Stroup ( Domenick Lombardozzi ) is ripped
off and later shot . But the detectives later learn that Bramer and Gallagher are n't the prime suspects when Bramer 's son Kevin gets abducted by Frank Stroup
, and to rescue the boy , Detective Nichols has to put himself in the middle of a hostage situation .
</item 20>
=== END ITEM id=d576cc945285c8fa ===
