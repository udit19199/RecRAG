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

This file has 3 items.

=== ITEM id=6ea7bca1af271a24 ===
Gold sentences and facts:
Sentence 0: Men 's ( 12 ) Basketball ( 3 ) : 1985 , 2016 , 2018 Cross Country ( 4 ) : 1966 , 1967 , 1968 , 1970 Football ( 1 ) : 2009 Indoor Track & Field ( 3 ) : 1968 , 1971 , 1979 Outdoor Track & Field ( 1 ) : 1957 Women 's ( 9 ) Cross Country ( 9 ) : 1989 , 1990 , 1991 , 1992 , 1993 , 1994 , 1998 , 2009 , 2010 see also : Big East Conference NCAA team championships List of NCAA schools with the most NCAA Division I championships
  Fact 0.0: Men's category: 12 NCAA championships in total.
  Fact 0.1: Men's basketball has 3 championships, in 1985, 2016 and 2018.
  Fact 0.2: Men's cross country has 4 championships, in 1966, 1967, 1968 and 1970.
  Fact 0.3: Men's football has 1 championship, in 2009.
  Fact 0.4: Men's indoor track and field has 3 championships, in 1968, 1971 and 1979.
  Fact 0.5: Men's outdoor track and field has 1 championship, in 1957.
  Fact 0.6: Women's category: 9 NCAA championships in total.
  Fact 0.7: Women's cross country has 9 championships, in 1989, 1990, 1991, 1992, 1993, 1994, 1998, 2009 and 2010.
  Fact 0.8: The text refers the reader to the Big East Conference NCAA team championships list.
  Fact 0.9: The text refers the reader to the list of NCAA schools with the most NCAA Division I championships.
Sentence 1: Basketball ( 3 ) : 1985 , 2016 , 2018
  Fact 1.0: Basketball has 3 championships, in 1985, 2016 and 2018.
Sentence 2: The Villanova Wildcats compete in the Big East Conference and are coached by Jay Wright . The team has traditionally divides its home schedule between its on - campus arena , the William B. Finneran Pavilion , and the Wells Fargo Center in South Philadelphia , for larger draws . During the 2017 - 18 season , the team played its entire home schedule that season at the Wells Fargo Center following the reconstruction of the Pavilion scheduled to be completed in time for the 2018 - 19 school year . Wright has taken the Wildcats to 12 postseason appearances including 7 consecutive trips ( 2005 -- 2011 ) and 5 consecutive trips ( 2013 - 2017 ) to the NCAA Tournament . The 2011 - 12 team struggled and missed postseason but Coach Wright brought a surprising young team back to the 2013 NCAA Tournament . Villanova has appeared in the NIT 17 times , winning in 1994 , and won the Big East Tournament in 1995 , 2015 and 2017 . The Wildcats have appeared in the NCAA Men 's Tournament 37 times , the 8th highest total in NCAA history have reached the Elite Eight 13 times . They have been to the Final Four of the NCAA Division I Men 's Basketball Tournament on five occasions . The 1939 team coached by Al Severance reached the inaugural NCAA Final Four played at the Palestra for the 1939 NCAA Basketball Tournament . All - American Howard Porter led a Wildcat team coached by Jack Kraft to Final Four of the 1971 NCAA University Division Basketball Tournament . Coach Rollie Massimino took Villanova to a surprising 1985 National Championship . Current Coach Jay Wright reached the Final Four at the 2009 NCAA Division I Men 's Basketball Tournament behind Dante Cunningham and Scottie Reynolds . The team most recently won the 2018 NCAA Division I Men 's Basketball Tournament for their third National Championship .
  Fact 2.0: The Villanova Wildcats compete in the Big East Conference.
  Fact 2.1: The Villanova Wildcats are coached by Jay Wright.
  Fact 2.2: The team has traditionally divided its home schedule between its on-campus arena, the William B. Finneran Pavilion, and the Wells Fargo Center in South Philadelphia.
  Fact 2.3: The Wells Fargo Center in South Philadelphia is used for larger draws.
  Fact 2.4: During the 2017-18 season, the team played its entire home schedule at the Wells Fargo Center.
  Fact 2.5: The Finneran Pavilion was being reconstructed during the 2017-18 season.
  Fact 2.6: The Finneran Pavilion reconstruction was scheduled to be completed in time for the 2018-19 school year.
  Fact 2.7: Jay Wright has taken the Wildcats to 12 postseason appearances.
  Fact 2.8: Jay Wright's postseason appearances include 7 consecutive trips to the NCAA Tournament, from 2005 to 2011.
  Fact 2.9: Jay Wright's postseason appearances include 5 consecutive trips to the NCAA Tournament, from 2013 to 2017.
  Fact 2.10: The 2011-12 Villanova team struggled and missed the postseason.
  Fact 2.11: Coach Wright brought a surprising young team back to the 2013 NCAA Tournament.
  Fact 2.12: Villanova has appeared in the NIT 17 times.
  Fact 2.13: Villanova won the NIT in 1994.
  Fact 2.14: Villanova won the Big East Tournament in 1995, 2015 and 2017.
  Fact 2.15: The Wildcats have appeared in the NCAA Men's Tournament 37 times.
  Fact 2.16: The Wildcats' 37 NCAA Men's Tournament appearances are the 8th highest total in NCAA history.
  Fact 2.17: The Wildcats have reached the Elite Eight 13 times.
  Fact 2.18: The Wildcats have been to the Final Four of the NCAA Division I Men's Basketball Tournament on five occasions.
  Fact 2.19: The 1939 Villanova team, coached by Al Severance, reached the inaugural NCAA Final Four.
  Fact 2.20: The inaugural NCAA Final Four was played at the Palestra for the 1939 NCAA Basketball Tournament.
  Fact 2.21: All-American Howard Porter led a Wildcat team, coached by Jack Kraft, to the Final Four of the 1971 NCAA University Division Basketball Tournament.
  Fact 2.22: Coach Rollie Massimino took Villanova to a surprising 1985 National Championship.
  Fact 2.23: Current coach Jay Wright reached the Final Four at the 2009 NCAA Division I Men's Basketball Tournament.
  Fact 2.24: Jay Wright's 2009 Final Four team was led by Dante Cunningham and Scottie Reynolds.
  Fact 2.25: The team most recently won the 2018 NCAA Division I Men's Basketball Tournament.
  Fact 2.26: The 2018 title was the team's third National Championship.
Sentence 3: Men 's ( 12 ) Basketball ( 3 ) : 1985 , 2016 , 2018 Cross Country ( 4 ) : 1966 , 1967 , 1968 , 1970 Football ( 1 ) : 2009 Indoor Track & Field ( 3 ) : 1968 , 1971 , 1979 Outdoor Track & Field ( 1 ) : 1957
  Fact 3.0: Men's category: 12 NCAA championships in total.
  Fact 3.1: Men's basketball has 3 championships, in 1985, 2016 and 2018.
  Fact 3.2: Men's cross country has 4 championships, in 1966, 1967, 1968 and 1970.
  Fact 3.3: Men's football has 1 championship, in 2009.
  Fact 3.4: Men's indoor track and field has 3 championships, in 1968, 1971 and 1979.
  Fact 3.5: Men's outdoor track and field has 1 championship, in 1957.

Retrieved items:
<item 1>
Villanova Wildcats
For the 2017 -- 18 season , they will play their home games at Jake Nevin Field House on the Villanova campus while the future Finneran Pavilion is undergoing
renovations . The Women 's basketball program started in 1969 and played under CIAW and AIAW through 1981 - 82 season before moving to NCAA Division I. In the
81 - 82 season , the Wildcats posted an outstanding 29 - 4 record and reached the Final Four of the 1982 AIAW Women 's Basketball Tournament before losing to
eventual National Champion , Rutgers . Through the 2009 - 10 season , the Villanova Women have a 669 - 413 alltime record since the program started in 1969 .
Previous head coaches include Liz Cawley ( 1969 -- 70 ) , Jane Sefranek - Stoltz ( 1970 -- 75 ) and Joan King ( 1975 -- 78 ) . The 1982 - 83 season was the
initial season for Villanova Women 's basketball to play NCAA Division I and they joined the Big East Conference that same season .
</item 1>

<item 2>
Villanova Wildcats
The women 's team has also had a multitude of success , producing 10 Big East team Championships and 7 NCAA team Championships . They have also produced 7
Olympians including Vicki Huber , Sonia O'Sullivan , Kim Certain , Kate Fonshell , Jen Rhines , Carmen Douma , and Carrie Tollefson . The Women 's team has won
28 Penn Relays Championships , which is the most wins by any women 's program . The current women 's coaches include head coach , Gina Procaccio , and assistant
head coach , Anthony Williams . At least one Villanova athlete has competed in every Summer Olympics since 1948 , winning a total of 13 medals ( 9 gold , 4
silver ) . Cross Country ( edit ) Villanova Men 's and Women 's Cross Country teams have a successful history of Big East and NCAA National Championships .
Villanova won both the Men 's and Women 's Big East Cross Country Team Titles in 2011 . The 2011 women 's Cross Country team finished as national runner - up
led by Sheila Reid individual title .
</item 2>

<item 3>
Villanova Wildcats
Peter Donohue ( President ) Order of Saint Augustine ( O.S.A. ) Media The Villanovan WXVU Athletics Villanova Wildcats Holy War Men 's basketball Women 's
basketball Men 's lacrosse Football ( Battle of the Blue ) The Pavilion Villanova Stadium Jake Nevin Field House Catholicism portal Links to related articles
Big East Conference Full members Butler Bulldogs Creighton Bluejays DePaul Blue Demons Georgetown Hoyas Marquette Golden Eagles Providence Friars St. John 's
Red Storm Seton Hall Pirates Villanova Wildcats Xavier Musketeers Associate members Cincinnati Bearcats ( women 's lacrosse ; leaving in 2018 ) Connecticut
Huskies ( field hockey , women 's lacrosse ; lacrosse leaving in 2018 ) Denver Pioneers ( men 's lacrosse , women 's lacrosse ) Florida Gators ( women 's
lacrosse ; leaving in 2018 ) Liberty Lady Flames ( field hockey ) Old Dominion Monarchs ( field hockey ; women 's lacrosse joining in 2018 ) Quinnipiac Bobcats
( field hockey ) Temple Owls ( field hockey , women 's lacrosse ;
</item 3>

<item 4>
Villanova Wildcats
NCAA.com . Jump up ^ http://fs.ncaa.org/Docs/stats/champs_records_book/Overall.pdf ^ Jump up to : The Villanovan , University restores club charter to men 's
rugby Sep. 22 , 2010 Jump up ^ Philly.com , Orphaned Rugby Club Wins On The Main Line Without Villanova , Dec. 24 , 1997 ,
http://articles.philly.com/1997-12-24/sports/25553859_1_screening-athletes-usa-rugby-football-union-rugby-injury Jump up ^ `` Villanova Rugby '' . Villanova
University Rugby Football Club . External links ( edit ) Official website Villanova University Academics School of Business School of Law Campus Arboretum
Villanova St. Thomas of Villanova Church Villanova , PA People Alumni List of Presidents Fr . Peter Donohue ( President ) Order of Saint Augustine ( O.S.A. )
</item 4>

<item 5>
Villanova Wildcats
All - American Howard Porter led a Wildcat team coached by Jack Kraft to Final Four of the 1971 NCAA University Division Basketball Tournament . Coach Rollie
Massimino took Villanova to a surprising 1985 National Championship . Current Coach Jay Wright reached the Final Four at the 2009 NCAA Division I Men 's
Basketball Tournament behind Dante Cunningham and Scottie Reynolds . The team most recently won the 2018 NCAA Division I Men 's Basketball Tournament for their
third National Championship . Villanova won the 1985 NCAA Division I Men 's Basketball Tournament with a historic 66 - 64 win over top - seeded Georgetown . The
eighth - seeded Wildcats ( unranked in the final AP poll ) beat Dayton ( at Dayton ) , top - seeded Michigan , Maryland and second - seeded North Carolina to
win the Southeast Regional en route to the Final Four in Lexington , Kentucky . After defeating 2 - seed Memphis State ( now known as Memphis ) in the national
semifinals , Villanova met defending champion and ten - point - favorite Georgetown , led by Patrick Ewing , in the title game on April 1 , 1985 .
</item 5>

<item 6>
Villanova Wildcats
Villanova was the Big East regular season and tournament champions in both 1985 - 86 and 1986 - 87 behind All - American Shelly Pennefather . During the 2008 -
09 season , Coach Perretta led the Wildcats to the NCAA Tournament for the ninth time in his Villanova career . This marked the ninth postseason appearance in
the previous 10 years for the Wildcats . After playing in the 2000 WNIT , Villanova went to four consecutive NCAA Tournaments from 2001 to 2004 before playing
in the WNIT in 2005 , 2006 and 2008 . The 2002 - 03 season was a special one for the Wildcats . In addition to an impressive 28 - 6 overall record and a 12 - 4
Big East Conference mark , the Wildcats won their third Big East Conference Tournament championship and first since 1987 with an improbable 52 - 48 upset over
previously unbeaten Connecticut . The win snapped Connecticut 's then NCAA Division I women 's basketball record of 70 - straight victories and ended
Connecticut 's streak of nine - straight conference tournament championships .
</item 6>

<item 7>
Villanova Wildcats
Villanova has won 4 NCAA Men 's Cross Country Team Championships covering 1966 , 1967 , 1968 and 1970 . NCAA Individual Cross Country Champions Victor Zwolak
1963 Patrick Tiernan 2016 Swimming and Diving ( edit ) Main article : Villanova Swimming and Diving In its history , Villanova Swimming and Diving has produced
several Olympians . Most recently Maddy Crippen competed in the 400m individual medley at the 2000 Olympics . At the 2008 Olympics , Villanova was represented
by Kristina Lennox - Silva . Lennox competed for Puerto Rico and swam the 400m freestyle and 200m butterfly . NCAA team Championships ( edit ) Villanova has 21
NCAA team national championships .
</item 7>

<item 8>
Villanova Wildcats
The team also schedules out of conference games , such as its preseaon wins over Columbia , UPenn , and Lehigh in the fall of 2016 . Following its regular
spring sevens schedule , the team also competes in the annual Philadelphia Cup at PPL Park which runs concurrent with the CRC . Winning the Philadelphia Cup
guarantees the Wildcats a spot in the CRC for the next year . See also ( edit ) Sports in Philadelphia # Collegiate sports References ( edit ) Jump up ^
Villanova Athletics Identity Standards Guide ( PDF ) . June 26 , 2012 . Retrieved April 10 , 2016 . Jump up ^ `` Seven basketball - only schools leaving the Big
East to start new conference '' . NCAA.com . National Collegiate Athletic Association . Associated Press . December 17 , 2012 . Retrieved March 27 , 2016 . Jump
up ^ `` Seven schools leaving Big East '' . ESPN . December 15 , 2012 . Retrieved December 16 , 2012 . Jump up ^ `` Villanova.com Harry Perretta Bio - Official
Athletic Site Official Athletic Site - Women 's Basketball '' .
</item 8>

<item 9>
Villanova Wildcats
Jump up ^ `` Harry Perreta '' . Villanova University . Jump up ^ 2009 Villanova Men 's Lacrosse Quick Facts ( PDF ) , Villanova University , retrieved May 14 ,
2009 . Jump up ^ Villanova claims first CAA title with 10 - 9 win over Towson Archived May 6 , 2009 , at the Wayback Machine. , Inside Lacrosse , May 2 , 2009 .
Jump up ^ Villanova Secures First CAA Men 's Lacrosse Title , National Collegiate Athletic Association , May 3 , 2009 . Jump up ^ Virginia crushes Villanova ,
18 -- 6 , faces Hopkins in next round , The Baltimore Sun , May 11 , 2009 . ^ Jump up to : `` RUNNOVA '' . Retrieved 2008 - 02 - 20 . Jump up ^ Villanova
magazine , Summer 2008 , `` Villanovans have won 20 Olympic Medals '' Jump up ^ `` 2011 DI mens team cross country results '' . NCAA.com .
</item 9>

<item 10>
Villanova Wildcats
617 ) record . Since moving to I - AA , Villanova has made 9 appearances in the I - AA / FCS playoffs making trips to the NCAA Semifinal in 2002 and 2010 and
winning the 2009 FCS National Championship . The Wildcats played in the NCAA Division I Football Championship game on December 18 , 2009 against the Montana
Grizzlies . The Wildcats beat the Grizzlies 23 -- 21 to win their first NCAA Division I - AA National Championship . Villanova played in bowl games following
the 1936 , 1947 , 1948 , 1961 , and 1962 college football seasons . After 87 seasons , the Board of Trustees voted to drop Football in April 1981 due to
financial losses and poor attendance . In April , 1984 , the Board of Trustees agreed to reinstate Football at a lower level as a non-scholarship program (
Division I schools could field a non-scholarship Division III program at the time ) and named Andy Talley as the head coach , with first Division III practice
that fall and first .
</item 10>

<item 11>
Villanova Wildcats
In 2010 and 2009 , the women 's cross country team won the NCAA Women 's Cross Country Championship under Coach Gina Procaccio . The 2010 victory was led by
individual national champion Sheila Reid of Villanova who repeated her NCAA individual crown in 2011 . The Wildcats hold the NCAA Division I record for the most
NCAA Team and Individual Women 's Cross Country Champions with 9 NCAA Team Championships ( ' 89 , ' 90 , ' 91 , ' 92 , ' 93 , ' 94 , ' 98 , ' 09 , ' 10 ) and 9
NCAA individual champions , 7 of which coincided . NCAA Individual Cross Country Champions Vicki Huber 1989 Sonia O'Sullivan 1990 , 1991 Carole Zajac 1992 ,
1993 Jennifer Rhines 1994 Carrie Tollefson 1997 Sheila Reid 2010 , 2011 The 2011 Villanova Men 's Cross Country team finished 13th in the Team competition at
NCAA meet .
</item 11>

<item 12>
Villanova Wildcats
Coach Michael Corrado has taken the team to its only two NCAA appearances in history during his 6 - year tenure and the school is poised for greater success in
upcoming seasons . Villanova rose as high as # 7 ranking and qualified for an at - large bid in the 2011 NCAA Tournament where they lost to the University of
Denver in the first round . During the regular season , the Wildcats drew over 6500 fans to a Big East match - up with Syracuse setting a new on - campus record
for Lacrosse . Brian Karalunas became the first USILA First Team All - American in Villanova history . Through 2009 , Villanova men 's lacrosse was a member of
the Colonial Athletic Association and won the CAA tournament for their first title in 2009 . The fourth - seeded Wildcats were the lowest - seeded championship
team in conference history . That season , Villanova also made their first NCAA tournament appearance , where they were routed in the first round by first -
seeded Virginia , 18 -- 6 . The 2004 team finished 13 - 3 playing against the stiff competition of the CAA .
</item 12>

<item 13>
Villanova Wildcats
The program began competing in Division I - AA ( now Division I FCS ) level during the 1988 season . Villanova football has sent 36 players to the NFL over the
years including Hall of Fame defensive end Howie Long , formerly of the Oakland Raiders and All - Pro running back Brian Westbrook of the Philadelphia Eagles .
Villanova plays the Delaware Fightin ' Blue Hens in the `` Battle of the Blue '' . Villanova leads the all - time series which was first played in 1895 by the
margin of 23 - 21 - 1 . The Wildcats have a current four - year series where they will play the Temple Owls for the Philadelphia `` Mayor 's Cup '' . Villanova
won the inaugural game in September 2009 but dropped the next two games to the FBS school . Villanova still leads the all - time series that started in 1928 by
the margin of 16 - 14 - 2 . The Wildcats also play the Penn Quakers in most recent seasons with many of the games held at historic Franklin Field . The series
was first played in 1905 and Villanova has an 11 - 5 lead .
</item 13>

<item 14>
Villanova Wildcats
This conference assumed the Big East name on July 1 , 2013 . Contents ( hide ) 1 Teams 1.1 Men 's basketball 1.2 Women 's basketball 1.3 Football 1.4 Men 's
lacrosse 1.5 Track and field 1.6 Cross country 1.7 Swimming and diving 2 NCAA team championships 3 Conference realignment 4 Notable non varsity sports 4.1 Rugby
5 See also 6 References 7 External links Teams ( edit ) Men 's sports Women 's sports Baseball Basketball Basketball Cross country Cross country Field hockey
Football Lacrosse Golf Rowing Lacrosse Soccer Soccer Softball Swimming & diving Swimming & diving Tennis Tennis Track & field Track & field Volleyball Waterpolo
† -- Track and field includes both indoor and outdoor . Men 's Basketball ( edit ) Main article : Villanova Wildcats men 's basketball The Villanova Wildcats
compete in the Big East Conference and are coached by Jay Wright . The team has traditionally divides its home schedule between its on - campus arena , the
William B. Finneran Pavilion , and the Wells Fargo Center in South Philadelphia , for larger draws .
</item 14>

<item 15>
Villanova Wildcats
During the 2017 - 18 season , the team played its entire home schedule that season at the Wells Fargo Center following the reconstruction of the Pavilion
scheduled to be completed in time for the 2018 - 19 school year . Wright has taken the Wildcats to 12 postseason appearances including 7 consecutive trips (
2005 -- 2011 ) and 5 consecutive trips ( 2013 - 2017 ) to the NCAA Tournament . The 2011 - 12 team struggled and missed postseason but Coach Wright brought a
surprising young team back to the 2013 NCAA Tournament . Villanova has appeared in the NIT 17 times , winning in 1994 , and won the Big East Tournament in 1995
, 2015 and 2017 . The Wildcats have appeared in the NCAA Men 's Tournament 37 times , the 8th highest total in NCAA history have reached the Elite Eight 13
times . They have been to the Final Four of the NCAA Division I Men 's Basketball Tournament on five occasions . The 1939 team coached by Al Severance reached
the inaugural NCAA Final Four played at the Palestra for the 1939 NCAA Basketball Tournament .
</item 15>

<item 16>
Villanova Wildcats
NCAA team Championships ( edit ) Villanova has 21 NCAA team national championships . Men 's ( 12 ) Basketball ( 3 ) : 1985 , 2016 , 2018 Cross Country ( 4 ) :
1966 , 1967 , 1968 , 1970 Football ( 1 ) : 2009 Indoor Track & Field ( 3 ) : 1968 , 1971 , 1979 Outdoor Track & Field ( 1 ) : 1957 Women 's ( 9 ) Cross Country
( 9 ) : 1989 , 1990 , 1991 , 1992 , 1993 , 1994 , 1998 , 2009 , 2010 see also : Big East Conference NCAA team championships List of NCAA schools with the most
NCAA Division I championships Conference realignment ( edit ) In December 2012 the presidents of seven Big East schools which do not sponsor FBS football ( also
sometimes referred to as the `` Catholic 7 '' ) , including Villanova , voted unanimously to leave the Big East and form a new conference .
</item 16>

<item 17>
Villanova Wildcats
Track and field ( edit ) Villanova University 's Track and field team has a history of athletic success that has spanned from championships in both incarnations
of the Big East Conference to NCAA championships . The men 's team has produced 69 NCAA championships , 36 indoor and 33 outdoor . The team has had 8 NCAA team
championships -- 4 cross country , 3 indoor ( ' 68 , ' 71 , ' 79 ) , 1 outdoor ( ' 57 ) . Prior to NCAA sponsoring Indoor T&F in 1965 , Villanova won 6 ICAAAA
Indoor T&F Championships ( ' 57 , ' 58 , ' 60 , ' 62 , ' 63 , ' 64 ) . Villanova has produced 28 athletes who have made appearances in the Olympics , 10 of whom
have medaled ( 7 Gold medals , 3 Silver medals ) . The men 's team has also won 112 Penn Relays Championships , which stands as the most wins by any school .
The men 's current coaches include head coach , Marcus O'Sullivan , and assistant head coach , Anthony Williams .
</item 17>

<item 18>
Villanova Wildcats
He has led the Wildcats to fourteen seasons of 20 wins or more . Since joining the Big East in 1982 , Perretta has compiled a 200 - 175 conference record
through 2010 . Shelly Pennefather , was recognized in 1987 as the nation 's top women 's college basketball player , winning the Margaret Wade Trophy and
earning Kodak All - America honors . Pennefather was the first 3 - time winner of the Big East Conference Women 's Basketball Player of the Year . She is the
all - time leading scorer in the history of Villanova basketball with 2408 points . Pennefather was named the best Colorado Girls High school player of all -
time and led Bishop Machebeuf Catholic High School to a 96 - 0 record and 3 State Championships . Football ( edit ) Main article : Villanova Wildcats football
The Wildcats compete in the Colonial Athletic Association and are coached by Andy Talley who is the winningest football coach in school history with a 190 - 117
- 1 (. 617 ) record .
</item 18>

<item 19>
Villanova Wildcats
The Wildcat squad remains the lowest overall seed in tournament history to win the championship , and their overall team shooting percentage of 78.6 % remains
an NCAA tournament record for a single game . This Championship Game is often cited among the greatest upsets in college basketball history . Ed Pinckney , who
shot 5 - of - 7 and had 16 points in the game , was named the NCAA Tournament 's Most Outstanding Player . On April 4 , 2016 , the Wildcats won their second
NCAA Championship in Men 's Basketball , the first time in 31 years . They beat the North Carolina Tar Heels 77 - 74 off a buzzer - beater shot by Kris Jenkins
with 0.5 seconds remaining in regulation . Two years later , on April 2 , 2018 , Villanova earned its third national championship beating the Michigan
Wolverines 79 - 62 . Women 's Basketball ( edit ) Main article : Villanova Wildcats women 's basketball 600th win The Villanova Wildcats women 's basketball
team are coached by Harry Perretta , now serving his 34th year as head coach of the team .
</item 19>

<item 20>
Villanova Wildcats
Villanova Wildcats - wikipedia Villanova Wildcats Jump to : navigation , search Villanova Wildcats University Villanova University Conference Big East
Conference CAA ( football & women 's rowing ) NCAA Division I / FCS Athletic director Mark Jackson Location Villanova , Pennsylvania Varsity teams 24 Football
stadium Villanova Stadium Basketball arena William B. Finneran Pavilion ( on campus ) Wells Fargo Center ( high - attendance games ) Baseball stadium Villanova
Ballpark at Plymouth Soccer stadium Higgins Soccer Complex Mascot Will D. Cat Nickname Wildcats Fight song `` V for Villanova '' Colors Navy Blue and White
Website www.villanova.com The Villanova Wildcats are the athletic teams of Villanova University . They compete in the Big East ( NCAA Division I ) for every
sport except football and women 's rowing , where they compete in the Colonial Athletic Association ( Football Championship Subdivision , formerly Division I -
AA , for football only ) . On December 15 , 2012 , Villanova and the other six Catholic , non-FBS schools announced that they were departing the Big East for a
new conference . This conference assumed the Big East name on July 1 , 2013 .
</item 20>
=== END ITEM id=6ea7bca1af271a24 ===

=== ITEM id=52599c2bd4cc589b ===
Gold sentences and facts:
Sentence 0: The soma ( cell body ) of each pseudounipolar neuron is located within a dorsal root ganglion . The axon leaves the cell body ( and out of the dorsal root ganglion ) into the dorsal root , where it splits into two branches . The central branch goes to the posterior ( dorsal ) horn of the spinal cord , where it forms synapses with other neurons . The peripheral branch travels through the distal dorsal root into the spinal nerve all the way until skin , joint , and muscle .
  Fact 0.0: The soma (cell body) of each pseudounipolar neuron is located within a dorsal root ganglion.
  Fact 0.1: The axon leaves the cell body.
  Fact 0.2: The axon leaves the dorsal root ganglion.
  Fact 0.3: The axon goes into the dorsal root.
  Fact 0.4: In the dorsal root, the axon splits into two branches.
  Fact 0.5: The central branch of the axon goes to the posterior (dorsal) horn of the spinal cord.
  Fact 0.6: The central branch forms synapses with other neurons.
  Fact 0.7: The peripheral branch travels through the distal dorsal root.
  Fact 0.8: The peripheral branch travels into the spinal nerve.
  Fact 0.9: The peripheral branch travels all the way until skin, joint, and muscle.

Retrieved items:
<item 1>
Brain
Each sensory system begins with specialized receptor cells , such as light - receptive neurons in the retina of the eye , or vibration - sensitive neurons in
the cochlea of the ear . The axons of sensory receptor cells travel into the spinal cord or brain , where they transmit their signals to a first - order sensory
nucleus dedicated to one specific sensory modality . This primary sensory nucleus sends information to higher - order sensory areas that are dedicated to the
same modality . Eventually , via a way - station in the thalamus , the signals are sent to the cerebral cortex , where they are processed to extract the
relevant features , and integrated with signals coming from other sensory systems . Motor control Motor systems are areas of the brain that are involved in
initiating body movements , that is , in activating muscles . Except for the muscles that control the eye , which are driven by nuclei in the midbrain , all the
voluntary muscles in the body are directly innervated by motor neurons in the spinal cord and hindbrain . Spinal motor neurons are controlled both by neural
circuits intrinsic to the spinal cord , and by inputs that descend from the brain .
</item 1>

<item 2>
Motor neuron
These are found in the spinal cord and appear white from the myelin surrounding axons . While these tracts exist for both efferent and afferent nerves ,
efferent nerves will carry signals down the spinal cord toward their effector target . These tracts also serve as the place of origin for lower motor neurons .
There are seven major white matter motor tracts to be found in the spinal cord and are listed below : Lateral Corticospinal Tract Rubrospinal Tract Lateral
Reticulospinal Tract Vestibulospinal tract Medial Reticulospinal Tract Tectospinal Tract Anterior Corticospinal Tract Lower motor neurons ( edit ) Lower motor
neurons are those that originate in the spinal cord and directly or indirectly innervate effector targets . The target of these neurons varies , but in the
somatic nervous system the target will be some sort of muscle fiber . There are three primary categories lower motor neurons , which can be further divided in
sub-categories .
</item 2>

<item 3>
Pseudounipolar neuron
Pseudounipolar neuron - wikipedia Pseudounipolar neuron Jump to : navigation , search Pseudounipolar neuron 1 : Pseudounipolar neuron , 2 : Bipolar neuron
Details System Nervous system Identifiers Latin neuron pseudounipolare TH H2. 00.06. 1.00047 Anatomical terms of neuroanatomy ( edit on Wikidata ) A
pseudounipolar neuron ( pseudo -- false , uni -- one ) is a kind of sensory neuron in the peripheral nervous system . This neuron contains an axon that has
split into two branches ; one branch runs to the periphery and the other to the spinal cord . Contents ( hide ) 1 Structure 1.1 In the dorsal root ganglia 1.2
In the sensory ganglia of cranial nerves 2 Function 2.1 Signal pathway 3 See also 4 References Structure ( edit ) By definition , a pseudounipolar neuron has
one axon with two branches : central and peripheral . These axonal branches should not be confused with dendrites .
</item 3>

<item 4>
Pseudounipolar neuron
Ganglion Ramus Ventral Root Ramus Ramus communicans Gray White Autonomic ganglion ( Preganglionic nerve fibers Postganglionic nerve fibers ) Connective tissues
Epineurium Perineurium Endoneurium Nerve fascicle Neuroglia Myelination : Schwann cell Neurilemma Myelin incisure Node of Ranvier Internodal segment Satellite
glial cell Neurons / nerve fibers Parts Soma Axon hillock Axon Telodendron Axon terminals Axoplasm Axolemma Neurofibril / neurofilament Dendrite Nissl body
Dendritic spine Apical dendrite / Basal dendrite Types Bipolar Unipolar Pseudounipolar Multipolar Interneuron Renshaw Afferent nerve fiber / Sensory neuron GSA
GVA SSA SVA fibers Ia or Aα Ib or Golgi or Aα II or Aβ and Aγ III or Aδ or fast pain IV or C or slow pain Efferent nerve fiber / Motor neuron GSE GVE SVE Upper
motor neuron Lower motor neuron α motorneuron β motorneuron γ motorneuron Termination Synapse Electrical synapse / Gap junction Chemical
</item 4>

<item 5>
Motor neuron
There are three primary categories lower motor neurons , which can be further divided in sub-categories . According to their targets , motor neurons are
classified into three broad categories : Somatic motor neurons Special visceral motor neurons General visceral motor neurons Somatic motor neurons ( edit )
Somatic motor neurons originate in the central nervous system , project their axons to skeletal muscles ( such as the muscles of the limbs , abdominal , and
intercostal muscles ) , which are involved in locomotion . The three types of these neurons are the alpha efferent neurons , beta efferent neurons , and gamma
efferent neurons . They are called efferent to indicate the flow of information from the central nervous system ( CNS ) to the periphery . Alpha motor neurons
innervate extrafusal muscle fibers , which are the main force - generating component of a muscle . Their cell bodies are in the ventral horn of the spinal cord
and they are sometimes called ventral horn cells . A single motor neuron may synapse with 150 muscle fibers on average . The motor neuron and all of the muscle
fibers to which it connects is a motor unit .
</item 5>

<item 6>
Brain
The intrinsic spinal circuits implement many reflex responses , and contain pattern generators for rhythmic movements such as walking or swimming . The
descending connections from the brain allow for more sophisticated control . The brain contains several motor areas that project directly to the spinal cord .
At the lowest level are motor areas in the medulla and pons , which control stereotyped movements such as walking , breathing , or swallowing . At a higher
level are areas in the midbrain , such as the red nucleus , which is responsible for coordinating movements of the arms and legs . At a higher level yet is the
primary motor cortex , a strip of tissue located at the posterior edge of the frontal lobe . The primary motor cortex sends projections to the subcortical motor
areas , but also sends a massive projection directly to the spinal cord , through the pyramidal tract . This direct corticospinal projection allows for precise
voluntary control of the fine details of movements . Other motor - related brain areas exert secondary effects by projecting to the primary motor areas . Among
the most important secondary areas are the premotor cortex , basal ganglia , and cerebellum .
</item 6>

<item 7>
Pseudounipolar neuron
These axonal branches should not be confused with dendrites . These sensory neurons are an exception to the typical neuron , in that they do not have separate
dendrites and an axonal process , but rather one branched process that serves both functions . The axon has a peripheral branch ( from the cell body to the
periphery : skin , joint and muscle ) and a central branch ( from the cell body to spinal cord ) . In the dorsal root ganglia ( edit ) The soma ( cell body ) of
each pseudounipolar neuron is located within a dorsal root ganglion . The axon leaves the cell body ( and out of the dorsal root ganglion ) into the dorsal root
, where it splits into two branches . The central branch goes to the posterior ( dorsal ) horn of the spinal cord , where it forms synapses with other neurons .
The peripheral branch travels through the distal dorsal root into the spinal nerve all the way until skin , joint , and muscle .
</item 7>

<item 8>
Motor neuron
the command of visceral muscles is disynaptic ( involving two neurons : the general visceral motor neuron located in the CNS , which synapses onto a ganglionic
neuron , located in the PNS , which synapses onto the muscle ) . All vertebrate motor neurons are cholinergic , that is , they release the neurotransmitter
acetylcholine . Parasympathetic ganglionic neurons are also cholinergic , whereas most sympathetic ganglionic neurons are noradrenergic , that is , they release
the neurotransmitter noradrenaline . ( see Table ) Motor neurons in Regenerative medicine ( edit ) Human lower motor neurons can be generated in vitro from
embryonic stem cells and induced pluripotent stem cells . See also ( edit ) Betz cell Central chromatolysis Motor dysfunction Nerve References ( edit ) Jump up
^ Tortora , Gerard ; Derrickson , Bryan ( 2014 ) . Principles of Anatomy & Physiology ( 14th ed . ) . New Jersey : John Wiley & Sons , Inc . pp. 406 , 502 , 541
. ISBN 978 - 1 - 118 - 34500 - 9 .
</item 8>

<item 9>
Motor neuron
segment Satellite glial cell Neurons / nerve fibers Parts Soma Axon hillock Axon Telodendron Axon terminals Axoplasm Axolemma Neurofibril / neurofilament
Dendrite Nissl body Dendritic spine Apical dendrite / Basal dendrite Types Bipolar Unipolar Pseudounipolar Multipolar Interneuron Renshaw Afferent nerve fiber /
Sensory neuron GSA GVA SSA SVA fibers Ia or Aα Ib or Golgi or Aα II or Aβ and Aγ III or Aδ or fast pain IV or C or slow pain Efferent nerve fiber / Motor neuron
GSE GVE SVE Upper motor neuron Lower motor neuron α motorneuron β motorneuron γ motorneuron Termination Synapse Electrical synapse / Gap junction Chemical
synapse Synaptic vesicle Active zone Postsynaptic density Autapse Ribbon synapse Neuromuscular junction Sensory receptors Meissner 's corpuscle Merkel nerve
ending Pacinian corpuscle Ruffini ending Muscle spindle Free nerve ending Nociceptor Olfactory receptor neuron Photoreceptor cell Hair cell Taste bud Retrieved
from `` https://en.wikipedia.
</item 9>

<item 10>
Motor neuron
; Mallatt , J. ( 1997 ) . Human Anatomy ( 2nd ed . ) . Menlo Park , CA : Benjamin / Cummings . ISBN 0 - 8053 - 4068 - 8 . ( hide ) Nervous tissue CNS Tissue
Types Grey matter White matter Projection fibers Association fiber Commissural fiber Lemniscus Funiculus Fasciculus Nerve tract Decussation Commissure Neuropil
Meninges Cell Types Neuronal Pyramidal Purkinje Granule Glial insulating : Myelination : Oligodendrocyte other Astrocyte Radial glial cell Ependymal cells
Tanycyte Microglia PNS General Dorsal Root Ganglion Ramus Ventral Root Ramus Ramus communicans Gray White Autonomic ganglion ( Preganglionic nerve fibers
Postganglionic nerve fibers ) Connective tissues Epineurium Perineurium Endoneurium Nerve fascicle Neuroglia Myelination : Schwann cell Neurilemma Myelin
incisure Node of Ranvier Internodal segment Satellite glial cell Neurons / nerve fibers Parts Soma Axon hillock Axon
</item 10>

<item 11>
Motor neuron
Branch of NS Position Neurotransmitter Somatic n / a Acetylcholine Parasympathetic Preganglionic Acetylcholine Parasympathetic Ganglionic Acetylcholine
Sympathetic Preganglionic Acetylcholine Sympathetic Ganglionic Norepinephrine * * Except fibers to sweat glands and certain blood vessels Motor neuron
neurotransmitters General visceral motor neurons ( edit ) These motor neurons indirectly innervate cardiac muscle and smooth muscles of the viscera ( the
muscles of the arteries ) : they synapse onto neurons located in ganglia of the autonomic nervous system ( sympathetic and parasympathetic ) , located in the
peripheral nervous system ( PNS ) , which themselves directly innervate visceral muscles ( and also some gland cells ) . In consequence : the motor command of
skeletal and branchial muscles is monosynaptic ( involving only one motor neuron , respectively , somatic and branchial , which synapses onto the muscle ) .
</item 11>

<item 12>
Brain
The brains of all species are composed primarily of two broad classes of cells : neurons and glial cells . Glial cells ( also known as glia or neuroglia ) come
in several types , and perform a number of critical functions , including structural support , metabolic support , insulation , and guidance of development .
Neurons , however , are usually considered the most important cells in the brain . The property that makes neurons unique is their ability to send signals to
specific target cells over long distances . They send these signals by means of an axon , which is a thin protoplasmic fiber that extends from the cell body and
projects , usually with numerous branches , to other areas , sometimes nearby , sometimes in distant parts of the brain or body . The length of an axon can be
extraordinary : for example , if a pyramidal cell , ( an excitatory neuron ) of the cerebral cortex were magnified so that its cell body became the size of a
human body , its axon , equally magnified , would become a cable a few centimeters in diameter , extending more than a kilometer .
</item 12>

<item 13>
Pseudounipolar neuron
β motorneuron γ motorneuron Termination Synapse Electrical synapse / Gap junction Chemical synapse Synaptic vesicle Active zone Postsynaptic density Autapse
Ribbon synapse Neuromuscular junction Sensory receptors Meissner 's corpuscle Merkel nerve ending Pacinian corpuscle Ruffini ending Muscle spindle Free nerve
ending Nociceptor Olfactory receptor neuron Photoreceptor cell Hair cell Taste bud Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Pseudounipolar_neuron&oldid=833952921 '' Categories : Afferent neurons Hidden categories : Pages with unresolved
properties Talk Contents About Wikipedia Čeština Deutsch Français Italiano Svenska 中文 Edit links This page was last edited on 3 April 2018 , at 05 : 01 . About
Wikipedia
</item 13>

<item 14>
Motor neuron
pp. 1090 -- 1099 . ISBN 978 - 1 - 118 - 34500 - 9 . Jump up ^ Sadler , T. ( 2010 ) . Langman 's medical embryology ( 11th ed . ) . Philadelphia : Lippincott
William & Wilkins . pp. 299 -- 301 . ISBN 978 - 0 - 7817 - 9069 - 7 . ^ Jump up to : Davis - Dusenbery , BN ; Williams , LA ; Klim , JR ; Eggan , K ( February
2014 ) . `` How to make spinal motor neurons '' . Development . 141 ( 3 ) : 491 -- 501 . doi : 10.1242 / dev. 097410 . PMID 24449832 .
</item 14>

<item 15>
Optic chiasm
The cranial nerves terminal Nuclei Septal nuclei Course no significant branches olfactory Nuclei Anterior olfactory nucleus Course olfactory bulb olfactory
tract optic Nuclei Lateral geniculate nucleus Course optic chiasm optic tract oculomotor Nuclei Oculomotor nucleus Edinger -- Westphal nucleus Branches superior
parasympathetic root of ciliary ganglion / ciliary ganglion inferior trochlear Nucleus Branches no significant branches trigeminal Nuclei PSN Spinal trigeminal
nucleus MN TMN Course trigeminal ganglion Branches ophthalmic maxillary mandibular abducens Nucleus Branches no significant branches facial near origin
intermediate nerve geniculate inside facial canal greater petrosal pterygopalatine ganglion nerve to the stapedius chorda tympani lingual nerve submandibular
ganglion at stylomastoid foramen posterior auricular suprahyoid digastric stylohyoid parotid plexus temporal zygomatic buccal mandibular cervical Nuclei Facial
motor nucleus Solitary nucleus Superior salivary nucleus vestibulocochlear Nuclei Vestibular nuclei Cochlear
</item 15>

<item 16>
Motor neuron
These columns are further explained in the table below . Motor Columns of Spinal Cord Motor Column Location in Spinal Cord Target Median Motor Column Present
entire length Axial muscles Hypaxial Motor Column Thoracic Region Body wall muscles Preganglionic Motor Column Thoracic Region Sympathetic ganglion Laterl Motor
Column Brachial and Lumbar region ( both regions are further divided into medial and lateral domains ) Muscles of the limbs Phrenic Motor Coulmn Cervical Region
Diaphragm Anatomy and Physiology ( edit ) Spinal cord tracts Location of lower motor neurons in spinal cord Upper motor neurons ( edit ) Upper motor neurons
originate in the motor cortex located in the precentral gyrus . The cells that make up the primary motor cortex are Betz cells , which are a type of pyramidal
cell . The axons of these cells descend from the cortex to form the corticospinal tract . White matter Tract ( edit ) White matter tracts are bundles of axons
and serve as means to propagate nerve impulses on a large scale . These are found in the spinal cord and appear white from the myelin surrounding axons .
</item 16>

<item 17>
Motor neuron
Motor neuron - wikipedia Motor neuron Jump to : navigation , search Motor neuron Micrograph of the hypoglossal nucleus showing motor neurons with their
characteristic coarse Nissl substance ( `` tigroid '' cytoplasm ) . H&E - LFB stain . Details Location Ventral horn of the spinal cord , some cranial nerve
nuclei Shape Projection neuron Function Excitatory projection ( to NMJ ) Neurotransmitter UMN to LMN : glutamate ; LMN to NMJ : ACh Presynaptic connections
Primary motor cortex via the Corticospinal tract Postsynaptic connections Muscle fibers and other neurons Identifiers MeSH D009046 NeuroLex ID nifext_103 TA
A14. 2.00. 021 FMA 5867 Anatomical terms of neuroanatomy ( edit on Wikidata ) A motor neuron ( or motoneuron ) is a neuron whose cell body is located in the
motor cortex , brainstem or the spinal cord , and whose axon ( fiber ) projects to the spinal cord or outside of the spinal cord to directly or indirectly
control effector organs , mainly muscles and glands . There are two types of motor neuron -- upper motor neurons and lower motor neurons .
</item 17>

<item 18>
Pseudounipolar neuron
. Cambridge : McGrawHill . p. 24 . ISBN 978 - 0838577011 . ^ Jump up to : MacCallum , Don . `` Peripheral Nervous System '' . Histology and Virtual Microscopy
Learning Resources . University of Michigan Medical School . Archived from the original on 7 July 2014 . Retrieved 24 June 2014 . Jump up ^ Miller 's Anatomy of
the Dog , By Howard E. Evans , Alexander de Lahunta , 4th ed , pp 565 ( hide ) Nervous tissue CNS Tissue Types Grey matter White matter Projection fibers
Association fiber Commissural fiber Lemniscus Funiculus Fasciculus Nerve tract Decussation Commissure Neuropil Meninges Cell Types Neuronal Pyramidal Purkinje
Granule Glial insulating : Myelination : Oligodendrocyte other Astrocyte Radial glial cell Ependymal cells Tanycyte Microglia PNS General Dorsal Root Ganglion
Ramus Ventral Root Ramus Ramus communicans Gray White Autonomic ganglion (
</item 18>

<item 19>
Pseudounipolar neuron
In the sensory ganglia of cranial nerves ( edit ) Pseudounipolar neurons are also found in the sensory ganglia of cranial nerves V , VII , IX and X , all mixed
- cranial nerves . The vestibulocochlear nerve , has the bipolar neuron type in both the spiral ganglion as well as Scarpa 's ganglion . Function ( edit )
Signal pathway ( edit ) These neurons have sensory receptors on skin , joints , muscles , and other parts of the body . The area of the axon that is closest to
the receptor is the trigger zone for the neuron . The signal is conducted through the axon to the dorsal root ganglion 's cell body , then through the axon and
ending at the sensory nuclei in the posterior horn of the spinal cord . See also ( edit ) Bipolar neuron Multipolar neuron Unipolar neuron References ( edit ) ^
Jump up to : Kandel , Eric R. ; Schwartz , James H. ; Mack , Thomas M. Jessell ( 2000 ) . Principles of neural Science ( 4th ed . ) . Cambridge : McGrawHill .
p. 24 .
</item 19>

<item 20>
Motor neuron
Nature Neuroscience. 15 ( 12 ) : 1636 -- 1644 . doi : 10.1038 / nn. 3242 . ISSN 1097 - 6256 . PMC 3676175 . PMID 23103965 . Jump up ^ Fitzpatrick , D. ( 2001 )
The Primary Motor Cortex : Upper Motor Neurons That Initiate Complex Voluntary Movements . In D. Purves , G.J. Augustine , D. Fitzpatrick , et al. ( Ed . ) ,
Neuroscience . Retrieved from https://www.ncbi.nlm.nih.gov/books/NBK10962/ Jump up ^ Tortora , G.J. , Derrickson , B. ( 2011 ) . The Spinal Cord and Spinal
Nerves . In B. Roesch , L. Elfers , K. Trost , et al. ( Ed . ) , Principles of Anatomy and Physiology ( pp. 443 - 468 ) . New Jersey : John Wiley & Sons , Inc .
Jump up ^ Fitzpatrick , D.
</item 20>
=== END ITEM id=52599c2bd4cc589b ===

=== ITEM id=6891e23c3f79392f ===
Gold sentences and facts:
Sentence 0: The Nightmare Before Christmas originated in a poem written by Tim Burton in 1982 , while he was working as an animator at Walt Disney Feature Animation . With the success of Vincent in the same year , Walt Disney Studios began to consider developing The Nightmare Before Christmas as either a short film or 30 - minute television special . Over the years , Burton 's thoughts regularly returned to the project , and in 1990 , he made a development deal with Disney . Production started in July 1991 in San Francisco ; Disney released the film through its Touchstone Pictures banner because the studio believed the film would be `` too dark and scary for kids '' .
  Fact 0.0: The Nightmare Before Christmas originated in a poem written by Tim Burton in 1982.
  Fact 0.1: Tim Burton wrote the poem in 1982 while he was working as an animator at Walt Disney Feature Animation.
  Fact 0.2: Walt Disney Studios began to consider developing The Nightmare Before Christmas in the same year as the success of Vincent.
  Fact 0.3: Walt Disney Studios considered developing The Nightmare Before Christmas as either a short film or a 30-minute television special.
  Fact 0.4: Tim Burton's thoughts regularly returned to The Nightmare Before Christmas over the years.
  Fact 0.5: Tim Burton made a development deal with Disney in 1990.
  Fact 0.6: Production of The Nightmare Before Christmas started in July 1991 in San Francisco.
  Fact 0.7: Disney released The Nightmare Before Christmas through its Touchstone Pictures banner.
  Fact 0.8: Disney released the film through Touchstone because the studio believed the film would be 'too dark and scary for kids'.

Retrieved items:
<item 1>
The Nightmare Before Christmas
The film was met with both critical and financial success , grossing over $76 million during its initial run . It was nominated for the Academy Award for Best
Visual Effects , a first for an animated film . The film has since been reissued by Walt Disney Pictures , and was re-released annually in Disney Digital 3 - D
from 2006 until 2009 , making it the first stop - motion animated feature to be entirely converted to 3D . Contents ( hide ) 1 Plot 2 Voice cast 3 Production
3.1 Development 3.2 Filming 4 Soundtracks 5 Release 5.1 Home media 5.2 Marketing 6 Reception 6.1 Box office 6.2 Critical response 6.3 Accolades 7 Possible
sequel 8 Related media 9 See also 10 Notes 11 References 12 Further reading 13 External links Plot ( edit ) Halloween Town is a fantasy world filled with
citizens such as deformed monsters , ghosts , ghouls , goblins , zombies , mummies , vampires , werewolves , and witches .
</item 1>

<item 2>
The Nightmare Before Christmas
Nightmare marked Burton 's third film in a row to have a Christmas setting . Burton could not direct because of his commitment to Batman Returns and he did not
want to be involved with `` the painstakingly slow process of stop motion '' . To adapt his poem into a screenplay , Burton approached Michael McDowell , his
collaborator on Beetlejuice . McDowell and Burton experienced creative differences , which convinced Burton to make the film as a musical with lyrics and
compositions by frequent collaborator Danny Elfman . Elfman and Burton created a rough storyline and two - thirds of the film 's songs . Elfman found writing
Nightmare 's eleven songs as `` one of the easiest jobs I 've ever had . I had a lot in common with Jack Skellington . '' Caroline Thompson still had yet to be
hired to write the screenplay . With Thompson 's screenplay , Selick stated , `` there are very few lines of dialogue that are Caroline 's . She became busy on
other films and we were constantly rewriting , re-configuring and developing the film visually . ''
</item 2>

<item 3>
The Nightmare Before Christmas
of the King ( 2003 ) Spider - Man 2 ( 2004 ) Batman Begins ( 2005 ) Superman Returns ( 2006 ) Enchanted ( 2007 ) The Curious Case of Benjamin Button ( 2008 )
Watchmen ( 2009 ) Alice in Wonderland ( 2010 ) Harry Potter and the Deathly Hallows -- Part 2 ( 2011 ) Life of Pi ( 2012 ) Her ( 2013 ) The Hobbit : The Battle
of the Five Armies ( 2014 ) Cinderella ( 2015 ) The Jungle Book ( 2016 ) Disney Christmas films Theatrical shorts Empty Socks ( 1927 ) Mickey 's Orphans ( 1931
) Santa 's Workshop ( 1932 ) Mickey 's Good Deed ( 1932 ) The Night Before Christmas ( 1933 ) Broken Toys ( 1935 ) Toy Tinkers ( 1949 ) Pluto 's Christmas Tree
( 1952 ) The Small One ( 1978 ) Mickey 's Christmas Carol ( 1983 ) The Little Matchgirl ( 2006 ) Olaf 's Frozen Adventure ( 2017 ) Theatrical
</item 3>

<item 4>
The Nightmare Before Christmas
The Nightmare Before Christmas - wikipedia The Nightmare Before Christmas Jump to : navigation , search This article is about the film . For other uses , see
The Nightmare Before Christmas ( disambiguation ) . The Nightmare Before Christmas Theatrical release poster Directed by Henry Selick Produced by Tim Burton
Denise Di Novi Screenplay by Caroline Thompson Story by Michael McDowell ( adaptation ) Based on Story and characters by Tim Burton Starring Chris Sarandon
Danny Elfman Catherine O'Hara William Hickey Glenn Shadix Paul Reubens Ken Page Ed Ivory Music by Danny Elfman Cinematography Pete Kozachik Edited by Stan Webb
Production companies Touchstone Pictures Skellington Productions Distributed by Buena Vista Pictures Release date October 29 , 1993 ( 1993 - 10 - 29 ) Running
time 76 minutes Country United States Language English Budget $18 million Box office $76.2 million The Nightmare Before Christmas ( also known as Tim Burton 's
The Nightmare Before Christmas ) is a 1993 American stop - motion animated musical dark fantasy film directed by Henry Selick , and produced and conceived by
Tim Burton .
</item 4>

<item 5>
The Nightmare Before Christmas
It tells the story of Jack Skellington , a resident from `` Halloween Town '' who stumbles through a portal to `` Christmas Town '' and decides to celebrate the
holiday , with some dastardly and comical consequences . Danny Elfman wrote the songs and score , and provided the singing voice of Jack . The principal voice
cast also includes Chris Sarandon , Catherine O'Hara , William Hickey , Ken Page , Paul Reubens , and Glenn Shadix . The Nightmare Before Christmas originated
in a poem written by Tim Burton in 1982 , while he was working as an animator at Walt Disney Feature Animation . With the success of Vincent in the same year ,
Walt Disney Studios began to consider developing The Nightmare Before Christmas as either a short film or 30 - minute television special . Over the years ,
Burton 's thoughts regularly returned to the project , and in 1990 , he made a development deal with Disney . Production started in July 1991 in San Francisco ;
Disney released the film through its Touchstone Pictures banner because the studio believed the film would be `` too dark and scary for kids '' .
</item 5>

<item 6>
The Nightmare Before Christmas
`` I think those are some of the most inventive moments in cartoon history , in no way racist , even though he was sometimes a villain . We went with Ken Page ,
who is a black singer , and he had no problem with it '' . Accolades ( edit ) The film was nominated for both the Academy Award for Best Visual Effects and the
Hugo Award for Best Dramatic Presentation . Nightmare won the Saturn Award for Best Fantasy Film , while Elfman won Best Music . Selick and the animators were
also nominated for their work . Elfman was nominated for the Golden Globe Award for Best Original Score . Most recently , the film ranked # 1 on Rotten Tomatoes
' `` Top 25 Best Christmas Movies '' list . The film is recognized by American Film Institute in these lists : 2008 : AFI 's 10 Top 10 : Nominated Animation
Film Possible sequel ( edit ) In 2001 , Disney began to consider producing a sequel , but rather than using stop motion , Disney wanted to use computer
animation . Burton convinced Disney to drop the idea .
</item 6>

<item 7>
The Nightmare Before Christmas
Other songs included are original holiday songs changed to incorporate the theme of the movie . The last song on the list , however , is the soundtrack for the
Disneyland Haunted Mansion Holiday ride . Release ( edit ) Disney decided to release the film under their Touchstone Pictures banner because they thought the
film would be `` too dark and scary for kids '' , Selick remembered . `` Their biggest fear , and why it was kind of a stepchild project , ( was ) they were
afraid of their core audience hating the film and not coming . '' To convey Burton 's involvement and attract a wider audience , Disney marketed the film as Tim
Burton 's The Nightmare Before Christmas . Burton explained that , `` ... it turned more into more of a brand - name thing , it turned into something else ,
which I 'm not quite sure about . '' The film premiered at the New York Film Festival on October 9 , and was given a limited release on October 15 , 1993 ,
before its wide theatrical release on October 29 .
</item 7>

<item 8>
The Nightmare Before Christmas
This dazzling mix of fun and fright also explodes the notion that animation is kid stuff. ... It 's 74 minutes of timeless movie magic . '' James Berardinelli
stated `` The Nightmare Before Christmas has something to offer just about everyone . For the kids , it 's a fantasy celebrating two holidays . For the adults ,
it 's an opportunity to experience some light entertainment while marveling at how adept Hollywood has become at these techniques . There are songs , laughs ,
and a little romance . In short , The Nightmare Before Christmas does what it intends to : entertain . '' Desson Thomson of The Washington Post enjoyed
stylistic features in common with Oscar Wilde , German Expressionism , the Brothers Grimm and The Cabinet of Dr. Caligari . Michael A. Morrison discusses the
influence of Dr. Seuss ' How the Grinch Stole Christmas ! on the film , writing that Jack parallels the Grinch and Zero parallels Max , the Grinch 's dog .
Philip Nel writes that the film `` challenges the wisdom of adults through its trickster characters '' , contrasting Jack as a `` good trickster '' with Oogie
Boogie , whom he also compares with Dr.
</item 8>

<item 9>
The Nightmare Before Christmas
He created concept art and storyboards for the project in collaboration with Rick Heinrichs , who also sculpted character models ; Burton later showed his and
Heinrichs ' works - in - progress to Henry Selick , also a Disney animator at the time . After the success of Vincent in 1982 , Disney started to consider
developing The Nightmare Before Christmas as either a short film or 30 - minute holiday television special . However , the project 's development eventually
stalled , as its tone seemed `` too weird '' to the company . As Disney was unable to `` offer his nocturnal loners enough scope '' , Burton was fired from the
studio in 1984 , and went on to direct the commercially successful films Beetlejuice and Batman . Director Henry Selick ( left ) and producer Tim Burton ( right
) on the Nightmare Before Christmas set . Over the years , Burton regularly thought about the project . In 1990 , Burton found out that Disney still owned the
film rights . He and Selick committed to produce a full - length film with the latter as director . Disney was looking forward to Nightmare `` to show
capabilities of technical and storytelling achievements that were present in Who Framed Roger Rabbit . ''
</item 9>

<item 10>
The Nightmare Before Christmas
E. Disney Walt Disney Don Hahn Jeffrey Katzenberg John Lasseter Peter Schneider Thomas Schumacher David Stainton Disney 's Nine Old Men Les Clark Marc Davis
Ollie Johnston Milt Kahl Ward Kimball Eric Larson John Lounsbery Wolfgang Reitherman Frank Thomas Related topics History Disney animators ' strike Disney
Renaissance Methods and technologies 12 basic principles of animation Computer Animation Production System Disney Animation : The Illusion of Life Multiplane
camera Documentaries Frank and Ollie ( 1995 ) The Sweatbox ( 2001 ) Dream On Silly Dreamer ( 2005 ) Waking Sleeping Beauty ( 2009 ) Other Disney animation units
Disney Television Animation DisneyToon Studios ( WDAS unit ) Lucasfilm Animation Marvel Animation Pixar Animation Studios Circle 7 ( defunct ) Miscellaneous
Alice Comedies Laugh - O - Gram Studio List of Disney animated shorts List of Disney theatrical animated features unproduced Oswald the Lucky Rabbit Mickey
Mouse ( film series ) Silly Symphonies Once Upon a Time Saturn Award for Best Fantasy Film The Golden Voyage of Sinbad ( 1973 ) Doc Savage : The Man of Bronze (
1974 / 75 ) The Holes ( 1976 ) Oh ,
</item 10>
=== END ITEM id=6891e23c3f79392f ===
