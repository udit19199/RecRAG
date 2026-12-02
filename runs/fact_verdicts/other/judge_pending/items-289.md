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

=== ITEM id=fa1e11b88dca8e2b ===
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
The women 's team has also had a multitude of success , producing 10 Big East team Championships and 7 NCAA team Championships . They have also produced 7
Olympians including Vicki Huber , Sonia O'Sullivan , Kim Certain , Kate Fonshell , Jen Rhines , Carmen Douma , and Carrie Tollefson . The Women 's team has won
28 Penn Relays Championships , which is the most wins by any women 's program . The current women 's coaches include head coach , Gina Procaccio , and assistant
head coach , Anthony Williams . At least one Villanova athlete has competed in every Summer Olympics since 1948 , winning a total of 13 medals ( 9 gold , 4
silver ) . Cross Country ( edit ) Villanova Men 's and Women 's Cross Country teams have a successful history of Big East and NCAA National Championships .
Villanova won both the Men 's and Women 's Big East Cross Country Team Titles in 2011 . The 2011 women 's Cross Country team finished as national runner - up
led by Sheila Reid individual title .
</item 1>

<item 2>
Villanova Wildcats
Coach Michael Corrado has taken the team to its only two NCAA appearances in history during his 6 - year tenure and the school is poised for greater success in
upcoming seasons . Villanova rose as high as # 7 ranking and qualified for an at - large bid in the 2011 NCAA Tournament where they lost to the University of
Denver in the first round . During the regular season , the Wildcats drew over 6500 fans to a Big East match - up with Syracuse setting a new on - campus record
for Lacrosse . Brian Karalunas became the first USILA First Team All - American in Villanova history . Through 2009 , Villanova men 's lacrosse was a member of
the Colonial Athletic Association and won the CAA tournament for their first title in 2009 . The fourth - seeded Wildcats were the lowest - seeded championship
team in conference history . That season , Villanova also made their first NCAA tournament appearance , where they were routed in the first round by first -
seeded Virginia , 18 -- 6 . The 2004 team finished 13 - 3 playing against the stiff competition of the CAA .
</item 2>

<item 3>
Villanova Wildcats
617 ) record . Since moving to I - AA , Villanova has made 9 appearances in the I - AA / FCS playoffs making trips to the NCAA Semifinal in 2002 and 2010 and
winning the 2009 FCS National Championship . The Wildcats played in the NCAA Division I Football Championship game on December 18 , 2009 against the Montana
Grizzlies . The Wildcats beat the Grizzlies 23 -- 21 to win their first NCAA Division I - AA National Championship . Villanova played in bowl games following
the 1936 , 1947 , 1948 , 1961 , and 1962 college football seasons . After 87 seasons , the Board of Trustees voted to drop Football in April 1981 due to
financial losses and poor attendance . In April , 1984 , the Board of Trustees agreed to reinstate Football at a lower level as a non-scholarship program (
Division I schools could field a non-scholarship Division III program at the time ) and named Andy Talley as the head coach , with first Division III practice
that fall and first .
</item 3>

<item 4>
Villanova Wildcats
Villanova has won 4 NCAA Men 's Cross Country Team Championships covering 1966 , 1967 , 1968 and 1970 . NCAA Individual Cross Country Champions Victor Zwolak
1963 Patrick Tiernan 2016 Swimming and Diving ( edit ) Main article : Villanova Swimming and Diving In its history , Villanova Swimming and Diving has produced
several Olympians . Most recently Maddy Crippen competed in the 400m individual medley at the 2000 Olympics . At the 2008 Olympics , Villanova was represented
by Kristina Lennox - Silva . Lennox competed for Puerto Rico and swam the 400m freestyle and 200m butterfly . NCAA team Championships ( edit ) Villanova has 21
NCAA team national championships .
</item 4>

<item 5>
Villanova Wildcats
This conference assumed the Big East name on July 1 , 2013 . Contents ( hide ) 1 Teams 1.1 Men 's basketball 1.2 Women 's basketball 1.3 Football 1.4 Men 's
lacrosse 1.5 Track and field 1.6 Cross country 1.7 Swimming and diving 2 NCAA team championships 3 Conference realignment 4 Notable non varsity sports 4.1 Rugby
5 See also 6 References 7 External links Teams ( edit ) Men 's sports Women 's sports Baseball Basketball Basketball Cross country Cross country Field hockey
Football Lacrosse Golf Rowing Lacrosse Soccer Soccer Softball Swimming & diving Swimming & diving Tennis Tennis Track & field Track & field Volleyball Waterpolo
† -- Track and field includes both indoor and outdoor . Men 's Basketball ( edit ) Main article : Villanova Wildcats men 's basketball The Villanova Wildcats
compete in the Big East Conference and are coached by Jay Wright . The team has traditionally divides its home schedule between its on - campus arena , the
William B. Finneran Pavilion , and the Wells Fargo Center in South Philadelphia , for larger draws .
</item 5>

<item 6>
Villanova Wildcats
Track and field ( edit ) Villanova University 's Track and field team has a history of athletic success that has spanned from championships in both incarnations
of the Big East Conference to NCAA championships . The men 's team has produced 69 NCAA championships , 36 indoor and 33 outdoor . The team has had 8 NCAA team
championships -- 4 cross country , 3 indoor ( ' 68 , ' 71 , ' 79 ) , 1 outdoor ( ' 57 ) . Prior to NCAA sponsoring Indoor T&F in 1965 , Villanova won 6 ICAAAA
Indoor T&F Championships ( ' 57 , ' 58 , ' 60 , ' 62 , ' 63 , ' 64 ) . Villanova has produced 28 athletes who have made appearances in the Olympics , 10 of whom
have medaled ( 7 Gold medals , 3 Silver medals ) . The men 's team has also won 112 Penn Relays Championships , which stands as the most wins by any school .
The men 's current coaches include head coach , Marcus O'Sullivan , and assistant head coach , Anthony Williams .
</item 6>

<item 7>
Villanova Wildcats
During the 2017 - 18 season , the team played its entire home schedule that season at the Wells Fargo Center following the reconstruction of the Pavilion
scheduled to be completed in time for the 2018 - 19 school year . Wright has taken the Wildcats to 12 postseason appearances including 7 consecutive trips (
2005 -- 2011 ) and 5 consecutive trips ( 2013 - 2017 ) to the NCAA Tournament . The 2011 - 12 team struggled and missed postseason but Coach Wright brought a
surprising young team back to the 2013 NCAA Tournament . Villanova has appeared in the NIT 17 times , winning in 1994 , and won the Big East Tournament in 1995
, 2015 and 2017 . The Wildcats have appeared in the NCAA Men 's Tournament 37 times , the 8th highest total in NCAA history have reached the Elite Eight 13
times . They have been to the Final Four of the NCAA Division I Men 's Basketball Tournament on five occasions . The 1939 team coached by Al Severance reached
the inaugural NCAA Final Four played at the Palestra for the 1939 NCAA Basketball Tournament .
</item 7>

<item 8>
Villanova Wildcats
All - American Howard Porter led a Wildcat team coached by Jack Kraft to Final Four of the 1971 NCAA University Division Basketball Tournament . Coach Rollie
Massimino took Villanova to a surprising 1985 National Championship . Current Coach Jay Wright reached the Final Four at the 2009 NCAA Division I Men 's
Basketball Tournament behind Dante Cunningham and Scottie Reynolds . The team most recently won the 2018 NCAA Division I Men 's Basketball Tournament for their
third National Championship . Villanova won the 1985 NCAA Division I Men 's Basketball Tournament with a historic 66 - 64 win over top - seeded Georgetown . The
eighth - seeded Wildcats ( unranked in the final AP poll ) beat Dayton ( at Dayton ) , top - seeded Michigan , Maryland and second - seeded North Carolina to
win the Southeast Regional en route to the Final Four in Lexington , Kentucky . After defeating 2 - seed Memphis State ( now known as Memphis ) in the national
semifinals , Villanova met defending champion and ten - point - favorite Georgetown , led by Patrick Ewing , in the title game on April 1 , 1985 .
</item 8>

<item 9>
Villanova Wildcats
NCAA.com . Jump up ^ http://fs.ncaa.org/Docs/stats/champs_records_book/Overall.pdf ^ Jump up to : The Villanovan , University restores club charter to men 's
rugby Sep. 22 , 2010 Jump up ^ Philly.com , Orphaned Rugby Club Wins On The Main Line Without Villanova , Dec. 24 , 1997 ,
http://articles.philly.com/1997-12-24/sports/25553859_1_screening-athletes-usa-rugby-football-union-rugby-injury Jump up ^ `` Villanova Rugby '' . Villanova
University Rugby Football Club . External links ( edit ) Official website Villanova University Academics School of Business School of Law Campus Arboretum
Villanova St. Thomas of Villanova Church Villanova , PA People Alumni List of Presidents Fr . Peter Donohue ( President ) Order of Saint Augustine ( O.S.A. )
</item 9>

<item 10>
Villanova Wildcats
The Wildcat squad remains the lowest overall seed in tournament history to win the championship , and their overall team shooting percentage of 78.6 % remains
an NCAA tournament record for a single game . This Championship Game is often cited among the greatest upsets in college basketball history . Ed Pinckney , who
shot 5 - of - 7 and had 16 points in the game , was named the NCAA Tournament 's Most Outstanding Player . On April 4 , 2016 , the Wildcats won their second
NCAA Championship in Men 's Basketball , the first time in 31 years . They beat the North Carolina Tar Heels 77 - 74 off a buzzer - beater shot by Kris Jenkins
with 0.5 seconds remaining in regulation . Two years later , on April 2 , 2018 , Villanova earned its third national championship beating the Michigan
Wolverines 79 - 62 . Women 's Basketball ( edit ) Main article : Villanova Wildcats women 's basketball 600th win The Villanova Wildcats women 's basketball
team are coached by Harry Perretta , now serving his 34th year as head coach of the team .
</item 10>

<item 11>
Villanova Wildcats
He has led the Wildcats to fourteen seasons of 20 wins or more . Since joining the Big East in 1982 , Perretta has compiled a 200 - 175 conference record
through 2010 . Shelly Pennefather , was recognized in 1987 as the nation 's top women 's college basketball player , winning the Margaret Wade Trophy and
earning Kodak All - America honors . Pennefather was the first 3 - time winner of the Big East Conference Women 's Basketball Player of the Year . She is the
all - time leading scorer in the history of Villanova basketball with 2408 points . Pennefather was named the best Colorado Girls High school player of all -
time and led Bishop Machebeuf Catholic High School to a 96 - 0 record and 3 State Championships . Football ( edit ) Main article : Villanova Wildcats football
The Wildcats compete in the Colonial Athletic Association and are coached by Andy Talley who is the winningest football coach in school history with a 190 - 117
- 1 (. 617 ) record .
</item 11>

<item 12>
Villanova Wildcats
The team also schedules out of conference games , such as its preseaon wins over Columbia , UPenn , and Lehigh in the fall of 2016 . Following its regular
spring sevens schedule , the team also competes in the annual Philadelphia Cup at PPL Park which runs concurrent with the CRC . Winning the Philadelphia Cup
guarantees the Wildcats a spot in the CRC for the next year . See also ( edit ) Sports in Philadelphia # Collegiate sports References ( edit ) Jump up ^
Villanova Athletics Identity Standards Guide ( PDF ) . June 26 , 2012 . Retrieved April 10 , 2016 . Jump up ^ `` Seven basketball - only schools leaving the Big
East to start new conference '' . NCAA.com . National Collegiate Athletic Association . Associated Press . December 17 , 2012 . Retrieved March 27 , 2016 . Jump
up ^ `` Seven schools leaving Big East '' . ESPN . December 15 , 2012 . Retrieved December 16 , 2012 . Jump up ^ `` Villanova.com Harry Perretta Bio - Official
Athletic Site Official Athletic Site - Women 's Basketball '' .
</item 12>

<item 13>
Villanova Wildcats
NCAA team Championships ( edit ) Villanova has 21 NCAA team national championships . Men 's ( 12 ) Basketball ( 3 ) : 1985 , 2016 , 2018 Cross Country ( 4 ) :
1966 , 1967 , 1968 , 1970 Football ( 1 ) : 2009 Indoor Track & Field ( 3 ) : 1968 , 1971 , 1979 Outdoor Track & Field ( 1 ) : 1957 Women 's ( 9 ) Cross Country
( 9 ) : 1989 , 1990 , 1991 , 1992 , 1993 , 1994 , 1998 , 2009 , 2010 see also : Big East Conference NCAA team championships List of NCAA schools with the most
NCAA Division I championships Conference realignment ( edit ) In December 2012 the presidents of seven Big East schools which do not sponsor FBS football ( also
sometimes referred to as the `` Catholic 7 '' ) , including Villanova , voted unanimously to leave the Big East and form a new conference .
</item 13>

<item 14>
Villanova Wildcats
Peter Donohue ( President ) Order of Saint Augustine ( O.S.A. ) Media The Villanovan WXVU Athletics Villanova Wildcats Holy War Men 's basketball Women 's
basketball Men 's lacrosse Football ( Battle of the Blue ) The Pavilion Villanova Stadium Jake Nevin Field House Catholicism portal Links to related articles
Big East Conference Full members Butler Bulldogs Creighton Bluejays DePaul Blue Demons Georgetown Hoyas Marquette Golden Eagles Providence Friars St. John 's
Red Storm Seton Hall Pirates Villanova Wildcats Xavier Musketeers Associate members Cincinnati Bearcats ( women 's lacrosse ; leaving in 2018 ) Connecticut
Huskies ( field hockey , women 's lacrosse ; lacrosse leaving in 2018 ) Denver Pioneers ( men 's lacrosse , women 's lacrosse ) Florida Gators ( women 's
lacrosse ; leaving in 2018 ) Liberty Lady Flames ( field hockey ) Old Dominion Monarchs ( field hockey ; women 's lacrosse joining in 2018 ) Quinnipiac Bobcats
( field hockey ) Temple Owls ( field hockey , women 's lacrosse ;
</item 14>

<item 15>
Villanova Wildcats
Villanova Wildcats - wikipedia Villanova Wildcats Jump to : navigation , search Villanova Wildcats University Villanova University Conference Big East
Conference CAA ( football & women 's rowing ) NCAA Division I / FCS Athletic director Mark Jackson Location Villanova , Pennsylvania Varsity teams 24 Football
stadium Villanova Stadium Basketball arena William B. Finneran Pavilion ( on campus ) Wells Fargo Center ( high - attendance games ) Baseball stadium Villanova
Ballpark at Plymouth Soccer stadium Higgins Soccer Complex Mascot Will D. Cat Nickname Wildcats Fight song `` V for Villanova '' Colors Navy Blue and White
Website www.villanova.com The Villanova Wildcats are the athletic teams of Villanova University . They compete in the Big East ( NCAA Division I ) for every
sport except football and women 's rowing , where they compete in the Colonial Athletic Association ( Football Championship Subdivision , formerly Division I -
AA , for football only ) . On December 15 , 2012 , Villanova and the other six Catholic , non-FBS schools announced that they were departing the Big East for a
new conference . This conference assumed the Big East name on July 1 , 2013 .
</item 15>

<item 16>
Villanova Wildcats
The program began competing in Division I - AA ( now Division I FCS ) level during the 1988 season . Villanova football has sent 36 players to the NFL over the
years including Hall of Fame defensive end Howie Long , formerly of the Oakland Raiders and All - Pro running back Brian Westbrook of the Philadelphia Eagles .
Villanova plays the Delaware Fightin ' Blue Hens in the `` Battle of the Blue '' . Villanova leads the all - time series which was first played in 1895 by the
margin of 23 - 21 - 1 . The Wildcats have a current four - year series where they will play the Temple Owls for the Philadelphia `` Mayor 's Cup '' . Villanova
won the inaugural game in September 2009 but dropped the next two games to the FBS school . Villanova still leads the all - time series that started in 1928 by
the margin of 16 - 14 - 2 . The Wildcats also play the Penn Quakers in most recent seasons with many of the games held at historic Franklin Field . The series
was first played in 1905 and Villanova has an 11 - 5 lead .
</item 16>

<item 17>
Villanova Wildcats
Villanova was the Big East regular season and tournament champions in both 1985 - 86 and 1986 - 87 behind All - American Shelly Pennefather . During the 2008 -
09 season , Coach Perretta led the Wildcats to the NCAA Tournament for the ninth time in his Villanova career . This marked the ninth postseason appearance in
the previous 10 years for the Wildcats . After playing in the 2000 WNIT , Villanova went to four consecutive NCAA Tournaments from 2001 to 2004 before playing
in the WNIT in 2005 , 2006 and 2008 . The 2002 - 03 season was a special one for the Wildcats . In addition to an impressive 28 - 6 overall record and a 12 - 4
Big East Conference mark , the Wildcats won their third Big East Conference Tournament championship and first since 1987 with an improbable 52 - 48 upset over
previously unbeaten Connecticut . The win snapped Connecticut 's then NCAA Division I women 's basketball record of 70 - straight victories and ended
Connecticut 's streak of nine - straight conference tournament championships .
</item 17>

<item 18>
Villanova Wildcats
Jump up ^ `` Harry Perreta '' . Villanova University . Jump up ^ 2009 Villanova Men 's Lacrosse Quick Facts ( PDF ) , Villanova University , retrieved May 14 ,
2009 . Jump up ^ Villanova claims first CAA title with 10 - 9 win over Towson Archived May 6 , 2009 , at the Wayback Machine. , Inside Lacrosse , May 2 , 2009 .
Jump up ^ Villanova Secures First CAA Men 's Lacrosse Title , National Collegiate Athletic Association , May 3 , 2009 . Jump up ^ Virginia crushes Villanova ,
18 -- 6 , faces Hopkins in next round , The Baltimore Sun , May 11 , 2009 . ^ Jump up to : `` RUNNOVA '' . Retrieved 2008 - 02 - 20 . Jump up ^ Villanova
magazine , Summer 2008 , `` Villanovans have won 20 Olympic Medals '' Jump up ^ `` 2011 DI mens team cross country results '' . NCAA.com .
</item 18>

<item 19>
Villanova Wildcats
In 2010 and 2009 , the women 's cross country team won the NCAA Women 's Cross Country Championship under Coach Gina Procaccio . The 2010 victory was led by
individual national champion Sheila Reid of Villanova who repeated her NCAA individual crown in 2011 . The Wildcats hold the NCAA Division I record for the most
NCAA Team and Individual Women 's Cross Country Champions with 9 NCAA Team Championships ( ' 89 , ' 90 , ' 91 , ' 92 , ' 93 , ' 94 , ' 98 , ' 09 , ' 10 ) and 9
NCAA individual champions , 7 of which coincided . NCAA Individual Cross Country Champions Vicki Huber 1989 Sonia O'Sullivan 1990 , 1991 Carole Zajac 1992 ,
1993 Jennifer Rhines 1994 Carrie Tollefson 1997 Sheila Reid 2010 , 2011 The 2011 Villanova Men 's Cross Country team finished 13th in the Team competition at
NCAA meet .
</item 19>

<item 20>
Villanova Wildcats
For the 2017 -- 18 season , they will play their home games at Jake Nevin Field House on the Villanova campus while the future Finneran Pavilion is undergoing
renovations . The Women 's basketball program started in 1969 and played under CIAW and AIAW through 1981 - 82 season before moving to NCAA Division I. In the
81 - 82 season , the Wildcats posted an outstanding 29 - 4 record and reached the Final Four of the 1982 AIAW Women 's Basketball Tournament before losing to
eventual National Champion , Rutgers . Through the 2009 - 10 season , the Villanova Women have a 669 - 413 alltime record since the program started in 1969 .
Previous head coaches include Liz Cawley ( 1969 -- 70 ) , Jane Sefranek - Stoltz ( 1970 -- 75 ) and Joan King ( 1975 -- 78 ) . The 1982 - 83 season was the
initial season for Villanova Women 's basketball to play NCAA Division I and they joined the Big East Conference that same season .
</item 20>
=== END ITEM id=fa1e11b88dca8e2b ===

=== ITEM id=82dc1d3a7f16b0c4 ===
Gold sentences and facts:
Sentence 0: The soundtrack for the 1968 film "Romeo and Juliet" was composed and conducted by Nino Rota.
  Fact 0.0: The soundtrack for the 1968 film "Romeo and Juliet" was composed by Nino Rota.
  Fact 0.1: The soundtrack for the 1968 film "Romeo and Juliet" was conducted by Nino Rota.
Sentence 1: Romeo and Juliet is a 1968 British-Italian romance film based on the tragic play of the same name (1591–1595) by William Shakespeare.
  Fact 1.0: Romeo and Juliet is a 1968 British-Italian romance film.
  Fact 1.1: Romeo and Juliet is based on the tragic play of the same name.
  Fact 1.2: The play Romeo and Juliet was written between 1591 and 1595.
  Fact 1.3: The play Romeo and Juliet was written by William Shakespeare.

Retrieved items:
<item 1>
Tinto Brass
Giovanni "Tinto" Brass (born 26 March 1933) is an Italian filmmaker.

 In the 1960s and 1970s, he directed many critically acclaimed avant-garde films of various genres.

 Today, he is mainly known for his later work in the erotic genre, with films such as "Caligula", "Così fan tutte" (released under the English title "All Ladies
Do It"), "Paprika", "Monella" ("Frivolous Lola") and "Trasgredire".
</item 1>

<item 2>
The Agony and the Ecstasy (film)
The Agony and the Ecstasy is a 1965 American film directed by Carol Reed, starring Charlton Heston as Michelangelo and Rex Harrison as Pope Julius II.

 The film was partly based on Irving Stone's biographical novel of the same name.

 This film deals with the conflicts of Michelangelo and Pope Julius II during the painting of the Sistine Chapel's ceiling.

 It also features a soundtrack co-written by prolific composers Alex North and Jerry Goldsmith.
</item 2>

<item 3>
The Cold Nose
The track "We Have to Respect Each Other" samples Shooby Taylor, the human horn, while the opening to "Forty Dollar Rug" samples "Il Teatrino Delle Suore" from
Nino Rota's soundtrack to Giulietta Degli Spiriti.
</item 3>

<item 4>
Il cappello di paglia di Firenze
Il cappello di paglia di Firenze (literally translated as "The Florentine Straw Hat" but usually titled in English language productions as "The Italian Straw
Hat") is an opera by Nino Rota to an Italian-language libretto by the composer and Ernesta Rota, based on the play "Le chapeau de paille d'Italie" by Eugène
Labiche and Marc Michel.
</item 4>

<item 5>
Il trittico
Il trittico ("The Triptych") is the title of a collection of three one-act operas, "Il tabarro", "Suor Angelica", and "Gianni Schicchi", by Giacomo Puccini.

 The work received its world premiere at the Metropolitan Opera on 14 December 1918.
</item 5>

<item 6>
West Side Story (film)
West Side Story is a 1961 American musical romantic drama film directed by Robert Wise and Jerome Robbins.

 The film is an adaptation of the 1957 Broadway musical of the same name, which in turn was inspired by William Shakespeare's play "Romeo and Juliet".

 It stars Natalie Wood, Richard Beymer, Russ Tamblyn, Rita Moreno, and George Chakiris, and was photographed by Daniel L. Fapp, A.S.C., in Super Panavision 70.

 Released on October 18, 1961 through United Artists, the film received high praise from critics and viewers, and became the second highest grossing film of the
year in the United States.

 The film was nominated for 11 Academy Awards and won 10, including Best Picture (as well as a special award for Robbins), becoming the record holder for the
most wins for a movie musical.
</item 6>

<item 7>
The Godfather (soundtrack)
The Godfather is the soundtrack from the film of the same name, released in 1972 by Paramount Records, and in 1991 on compact disc by MCA.

 Unless noted, the cues were composed by Nino Rota and conducted by Carlo Savina (who was credited on the LP, but not the CD).

 The song "I Have but One Heart" is sung by Al Martino, who performed it in the film as character Johnny Fontane.
</item 7>

<item 8>
Romeo and Juliet (1968 film soundtrack)
The soundtrack for the 1968 film "Romeo and Juliet" was composed and conducted by Nino Rota.

 It was originally released as a vinyl record, containing nine entries, most notably the song "What Is a Youth", composed by Nino Rota, written by Eugene Walter
and performed by Glen Weston.

 The music score won a Silver Ribbon award of the Italian National Syndicate of Film Journalists in 1968 and was nominated for two other awards (BAFTA Award for
Best Film Music in 1968 and Golden Globe Award for Best Original Score in 1969).
</item 8>

<item 9>
The Godfather Part II (soundtrack)
The Godfather Part II is the soundtrack from the movie of the same name, released in 1974 by ABC, and 1991 on compact disc by MCA.

 The original score was composed by Nino Rota and conducted by Carmine Coppola, who also provided source music for the film.

 Rota expands upon two of the three main themes from the first film: "The Godfather Waltz" and "Michael's Theme", while "The Love Theme" from the first film
makes a brief appearance during a flashback sequence ("Remember Vito Andolini").

 There are several new themes, including one for Kay (Diane Keaton), and two for young Vito (Robert De Niro): "The Immigrant Theme" and "The Tarantella",
introduced in "A New Carpet".
</item 9>

<item 10>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 10>

<item 11>
Romeo and Juliet (1968 film)
Romeo and Juliet is a 1968 British-Italian romance film based on the tragic play of the same name (1591–1595) by William Shakespeare.
</item 11>

<item 12>
Marc Blitzstein
Marcus Samuel Blitzstein (March 2, 1905January 22, 1964), was an American composer, lyricist, and librettist.

 He won national attention in 1937 when his pro-union musical "The Cradle Will Rock", directed by Orson Welles, was shut down by the Works Progress
Administration.

 He is known for "The Cradle Will Rock" and for his Off-Broadway translation/adaptation of "The Threepenny Opera" by Bertolt Brecht and Kurt Weill.

 His works also include the opera "Regina", an adaptation of Lillian Hellman's play "The Little Foxes"; the Broadway musical "Juno", based on Seán O'Casey's
play "Juno and the Paycock"; and "No for an Answer".

 He completed translation/adaptations of Brecht's and Weill's musical play "Rise and Fall of the City of Mahagonny" and of Brecht's play "Mother Courage and Her
Children" with music by Paul Dessau.
</item 12>

<item 13>
Moonstruck
Moonstruck is a 1987 American romantic comedy film directed by Norman Jewison and written by John Patrick Shanley.

 It is about a widowed 37-year-old Italian-American woman (Cher) who falls in love with her fiancé's (Danny Aiello) estranged, hot-tempered younger brother
(Nicolas Cage).

 Vincent Gardenia and Olympia Dukakis play supporting roles.
</item 13>

<item 14>
Amarcord Nino Rota
Amarcord Nino Rota is an album by various artists, recorded as a tribute to composer Nino Rota.
</item 14>

<item 15>
Bruce Rowland
Bruce Rowland (born May 9, 1942 in Melbourne) is a well-known Australian composer.

 He composed the soundtrack for the 1982 movie "The Man from Snowy River", as well as the soundtrack for its 1988 sequel "The Man from Snowy River II" (which
has the United States title of "Return to Snowy River", and the United Kingdom title of "The Untamed").

 Both films were based on Banjo Paterson's poem The Man from Snowy River.

 His other film scores include "Now and Forever" (1983), "Phar Lap" (1983), "Bushfire Moon" (1987), "Cheetah" (1989), "Weekend with Kate" (1990), "Gross
Misconduct" (1993), "Andre" (1994), "Lightning Jack" (1994), "Zeus and Roxanne" (1997) and the TV movie "" (1997).
</item 15>

<item 16>
Our Tune
Our Tune is a long-standing feature/segment on British radio presented by broadcaster Simon Bates.

 Having begun by at least 1979 it was originally part of his mid-morning show on BBC Radio 1, where it aired daily throughout the 1980s and early 1990s.

 The feature has more recently been heard on Smooth Radio, where Bates presented the Breakfast Show from 2011 to 2014.

 An edition of "Our Tune" typically features a personal story submitted by a listener together with a song that has significance to the person or situation.

 Many of these stories, which are read out over Nino Rota's Love Theme from "Romeo and Juliet" have a tragic narrative such as illness or death, although not
all end on such an unhappy note.
</item 16>

<item 17>
John Steiner
He found himself in demand in Italy and moved there, appearing in a great number of Italian exploitation and B-films including police actioners ("Violent
Rome"), westerns ("Mannaja"), war films ("The Last Hunter"), nazisploitation ("Deported Women of the SS Special Section"), sci-fi adventure films ("Yor, the
Hunter from the Future"), and horror films, such as Mario Bava's "Shock", Dario Argento's "Tenebrae", and Ruggero Deodato's "Body Count".

 He also became a favourite of famed Italian filmmaker Tinto Brass, featuring in "Salon Kitty", the infamous "Caligula", "Action", and "Paprika".
</item 17>

<item 18>
8½
8½ (Italian title: Otto e mezzo ] ) is a 1963 semi-autobiographical comedy-drama film directed by Federico Fellini.

 Co-scripted by Fellini, Tullio Pinelli, Ennio Flaiano, and Brunello Rondi, it stars Marcello Mastroianni as Guido Anselmi, a famous Italian film director.

 Shot in black-and-white by cinematographer Gianni di Venanzo, the film features a soundtrack by Nino Rota with costume and set designs by Piero Gherardi.
</item 18>

<item 19>
Concorde Affaire '79
Concorde Affaire '79 (1979) (Italian: "Affare Concorde" ), also known as The Concorde Affair, is an Italian action thriller directed by Ruggero Deodato and
written by Ernesto Gastaldi and Renzo Genta.

 Released in the same year as "The Concorde ... Airport '79" and featuring actor Joseph Cotten, who appeared in "Airport '77", the film was an attempt by
producers to take advantage of the success of the "Airport" film franchise of the 1970s.
</item 19>

<item 20>
Giuseppe Verdi (film)
Giuseppe Verdi is a 1938 Italian biographical film directed by Carmine Gallone and starring Fosco Giachetti, Gaby Morlay and Germana Paolieri.

 The film portrays the life of the composer Giuseppe Verdi (1813-1901).

 The casting of Giachetti as Verdi was intended to emphasise the composer's patriotism, as he had recently played patriotic roles in films such as "The White
Squadron".

 The film was made at the Cinecittà Studios in Rome.

 The film is also known by the alternative title The Life of Giuseppe Verdi.
</item 20>
=== END ITEM id=82dc1d3a7f16b0c4 ===

=== ITEM id=4de5d2d6203fefee ===
Gold sentences and facts:
Sentence 0:  is a board game created by Glenn Drover and published by Eagle Games in 2003.
  Fact 0.0: The board game in this sentence was created by Glenn Drover.
  Fact 0.1: The board game in this sentence was published by Eagle Games in 2003.
Sentence 1: Can't Stop is a board game designed by Sid Sackson originally published by Parker Brothers in 1980, and was long out of print in the United States.
  Fact 1.0: Can't Stop is a board game designed by Sid Sackson.
  Fact 1.1: Can't Stop was originally published by Parker Brothers in 1980.
  Fact 1.2: Can't Stop was long out of print in the United States.

Retrieved items:
<item 1>
Attack! (board game)
Attack!

 is a board game created by Glenn Drover and published by Eagle Games in 2003.

 It is a light war game that is midway between "Risk" and "Axis and Allies" in complexity.

 The game is loosely set in the 1930s and includes plastic pieces featuring tanks, planes, infantry, and artillery.

 "Attack!"

 won the Origins Award for "Best Historical Game 2003".
</item 1>

<item 2>
Atari Corporation, formed in 1984 after Jack Tramiel bought Atari’s computer and console divisions, made systems including the ST, 7800, Lynx, and Jaguar before
merging with JTS in 1996; Hasbro acquired its IP in 1998. Atari-related computing included Megamax C, a fast ST compiler; TOS/GEM and efforts toward
multitasking successors; Happy disk-drive upgrades; ATASCII for 8-bit computers; and the ST, an early
</item 2>

<item 3>
Can't Stop (board game)
Can't Stop is a board game designed by Sid Sackson originally published by Parker Brothers in 1980, and was long out of print in the United States.

 It was reprinted by Face 2 Face Games in 2007.

 An iOS version was developed by Playdek and released in 2012.

 The goal of the game is to "claim" (get to the top of) three of the columns before any of the other players can.

 But the more that the player risks rolling the dice during a turn, the greater the risk of losing the advances made during that turn.
</item 3>

<item 4>
Crash (card game)
Crash is a British card game extension of Nine-card Brag.

 In Crash, there is no betting, as in Brag, but rather players aim to reach a total of 11 points, gained over successive deals.
</item 4>

<item 5>
Triomphe
Triomphe (French for triumph) is a card game dating from the late 15th century.

 It most likely originated in France or Spain (as triunfo) and later spread to the rest of Europe.

 When the game arrived in Italy, it shared a similar name with the pre-existing game and deck known as "trionfi" (tarot).

 While trionfi has a fifth suit that acts as permanent trumps, triomphe randomly selects one of the existing four suits as trumps.

 Another common feature of this game is the robbing of the stock.

 Triomphe became so popular that during the 16th century the earlier game of trionfi was gradually renamed tarocchi, tarot, or tarock.

 This game is the origin of the English word "trump" and is the ancestor of many trick-taking games like Euchre (via Écarté) and Whist (via Ruff and Honours).
</item 5>

<item 6>
Kill Doctor Lucky
Kill Doctor Lucky is a humorous board game designed by James Ernest and released in 1996 by Cheapass Games.

 In 1998, "Kill Doctor Lucky" won the Origins Award for "Best Abstract Board Game of 1997".
</item 6>

<item 7>
Uncle Wiggily (board game)
Uncle Wiggily Game is a track board game based on a character in a series of children's books by American writer Howard Roger Garis.

 The game is of the "racing" variety in the style of the European "Goose Game".

 Players advance along the track from Uncle Wiggily's Bungalow to Dr. Possum's House.

 There is no optimal strategy involved as play entirely rests upon a random drawing of the cards.

 The game was first published by Milton Bradley in 1916 and has seen several editions with minor modifications over the years.

 "Uncle Wiggily" remains one of the first and favorite games of childhood, and, with "Candy Land", is considered a classic juvenile American board game.
</item 7>

<item 8>
TriBond
TriBond is a board game that has sold over 3 million copies in 14 countries since its release in 1990.

 It requires players to determine a common bond between three subjects.

 It follows in the tradition of "Trivial Pursuit", "Outburst" and other adult boardgames that require a wide range of knowledge but "TriBond" requires some
problem solving ability as well.
</item 8>

<item 9>
Plaid Hat Games
Plaid Hat Games is a United States-based board game studio.

 Plaid Hat Games was founded in 2009.

 Board game designer Colby Dauch formed a board game publishing company in order to release the companies first game, Summoner Wars.
</item 9>

<item 10>
Dungeons &amp; Dragons Basic Game
The Dungeons & Dragons Basic Game is an introductory version of "Dungeons & Dragons" ("D&D") role-playing game packaged in the form of a board game.

 The original game was released in 2004 by Wizards of the Coast and was designed by Jonathan Tweet, one of the "D&D" 3rd edition designers.

 A new version of this game was released in September 2006.
</item 10>

<item 11>
Crazy Castle (series)
The "Crazy Castle" series is an action-puzzle game series created by Kemco and released on the Famicom Disk System, NES, Game Boy, Game Boy Color and Game Boy
Advance.

 It stars different popular cartoon characters, most notably the Warner Bros. cartoon character, Bugs Bunny, and the Walt Disney cartoon character, Mickey
Mouse.
</item 11>

<item 12>
Alhambra (board game)
Alhambra (German: Der Palast von Alhambra , literally "The Palace of the Alhambra") is a 2003 tile-based German-style board game designed by Dirk Henn.

 It was originally published in Germany by Queen Games in a language-interdependent version; an English-specific version was released in North America by the
now-defunct Überplay.

 The game is an Arabian-themed update, set during the construction of the Alhambra palace in 14th century Granada, of the 1998 stock trading board game "Stimmt
So!"

, which in turn was an update of the 1992 mafia influence board game "Al Capone"; the original version was subsequently released as "".
</item 12>

<item 13>
TriBond (1990) is a knowledge-and-reasoning board game sold in 14 countries. Tapp-Tarock, an Austrian three-player tarot game recorded in 1821, was once popular
in Viennese cafés. Three-card brag, a 16th-century British bluffing game descended from Primero, helped inspire poker. Triomphe, a late-15th-century
trick-taking game, introduced randomly chosen trumps and inspired many later games. Ombre
</item 13>

<item 14>
Icehouse pyramids are stackable game pieces invented by Andrew Looney and John Cooper in 1987; Treehouse uses a die to guide moves matching players’
configurations to a shared one. Awithlaknannai Mosona is a Zuni Alquerque-related capture game documented in 1907. Alhambra (2003) is Dirk Henn’s Arabian-themed
tile game. Brunei’s Pasang scores captured tokens; Punjab’s Sher-bakar is a tiger hunt
</item 14>

<item 15>
Atari Corporation
Atari Corporation was an American manufacturer of computers and video game consoles from 1984 to 1996.

 Atari Corp. was founded in July 1984 when Warner Communications sold the home computing and game console divisions of Atari, Inc. to Jack Tramiel.

 Its chief products were the Atari ST, , Atari 7800, Atari Lynx, and Atari Jaguar.

 The company reverse merged with JTS Inc. in 1996, becoming a small division, which itself closed when JTS liquidated the IP to Hasbro Interactive in 1998.
</item 15>

<item 16>
The entries cover games across several eras and genres: Japan-only 1989 Famicom game *A Week of Garfield*, based on the comic; *Kill Doctor Lucky*, a humorous
1996 board game that won a 1997 Origins Award; Sid Sackson’s dice-risk racing game *Can’t Stop* (1980; reprinted 2007, iOS 2012); 2003 light war game *Attack!*,
also an Origins Award winner; the luck-based
</item 16>

<item 17>
Diplomacy (game)
Diplomacy is a strategic board game created by Allan B. Calhamer in 1954 and released commercially in 1959.

 Its main distinctions from most board wargames are its negotiation phases (players spend much of their time forming and betraying alliances with other players
and forming beneficial strategies) and the absence of dice and other game elements that produce random effects.

 Set in Europe before the beginning of World War I, "Diplomacy" is played by two to seven players, each controlling the armed forces of a major European power
(or, with fewer players, multiple powers).

 Each player aims to move his or her few starting units and defeat those of others to win possession of a majority of strategic cities and provinces marked as
"supply centers" on the map; these supply centers allow players who control them to produce more units.
</item 17>

<item 18>
Francis Tresham (game designer)
Francis Tresham is a United Kingdom-based board game designer who has been producing board games since the early 1970s.

 Tresham founded and ran games company Hartland Trefoil (founded 1971), a company well known for its "Civilization" board game, until its sale to MicroProse in
1997.

 His "1829" game was the first of the "18xx" board game series and some of his board games have inspired Sid Meier computer games such as "Railroad Tycoon".
</item 18>

<item 19>
The Dungeons & Dragons Basic Set, first published in 1977 and revised by Holmes, Moldvay, Cook, and Mentzer, inspired several expansions and beginner products.
These include the Companion Set (1984), Master Rules (1985), and Immortals Rules (1986); the 1991 New Easy-to-Master Game replaced the Basic Set. Beginner
adventures included Gygax’s Keep on the Borderlands (1979) and Moldvay’s partially developed, low-level
</item 19>

<item 20>
Castle Ravenloft Board Game
Castle Ravenloft Board Game is a 2010 board game published by Wizards of the Coast.

 It was the first game released in the Dungeons & Dragons Adventure System board game series.
</item 20>
=== END ITEM id=4de5d2d6203fefee ===

=== ITEM id=f0c2949c079f8f56 ===
Gold sentences and facts:
Sentence 0: `` Sacrifice '' is a ballad performed by musician Elton John . The lyrics are by Bernie Taupin and the music by John . The song appears on the 1989 album Sleeping with the Past . It was first released in October 1989 , then in 1990 , and was the second single from the album . It achieved success , particularly in France and the UK , where it became his first solo chart - topper , spending five weeks at the top .
  Fact 0.0: 'Sacrifice' is a ballad performed by musician Elton John.
  Fact 0.1: The lyrics of 'Sacrifice' are by Bernie Taupin.
  Fact 0.2: The music of 'Sacrifice' is by Elton John.
  Fact 0.3: 'Sacrifice' appears on the 1989 album Sleeping with the Past.
  Fact 0.4: 'Sacrifice' was first released in October 1989.
  Fact 0.5: 'Sacrifice' was released in 1990.
  Fact 0.6: 'Sacrifice' was the second single from the album Sleeping with the Past.
  Fact 0.7: 'Sacrifice' achieved success, particularly in France and the UK.
  Fact 0.8: 'Sacrifice' became Elton John's first solo chart-topper in France and the UK.
  Fact 0.9: 'Sacrifice' spent five weeks at the top of the chart.

Retrieved items:
<item 1>
Sacrifice (song)
The lyrics are by Bernie Taupin and the music by John . The song appears on the 1989 album Sleeping with the Past . It was first released in October 1989 , then
in 1990 , and was the second single from the album . It achieved success , particularly in France and the UK , where it became his first solo chart - topper ,
spending five weeks at the top . A country music cover of the song was performed by Don Henley and Vince Gill as part of the 2018 tribute album Restoration :
Reimagining the Songs of Elton John and Bernie Taupin . Contents ( hide ) 1 Overview 1.1 Background and writing 1.2 Music video 1.3 Chart performance 2 Track
listings 3 Charts and sales 3.1 Weekly charts 3.2 Year - end charts 3.3 Certifications and sales 4 Personnel 5 References 6 External links Overview ( edit )
Background and writing ( edit ) `` Sacrifice '' is inspired both by the Aretha Franklin song `` Do Right Woman , Do Right Man '' and described as a Percy Sledge
song by Elton John .
</item 1>

<item 2>
Sacrifice (song)
Sacrifice ( song ) - wikipedia Sacrifice ( song ) Jump to : navigation , search For other songs with the same title , see Sacrifice ( disambiguation ) § Songs .
`` Sacrifice '' Single by Elton John from the album Sleeping with the Past A-side `` Healing Hands '' ( second release ) B - side `` Love Is a Cannibal '' (
first release ) Released October 1989 ( first release ) May 1990 ( second release ) Format CD , vinyl record ( 7 '' and 12 `` ) , audio cassette Length 5 : 11
Label Rocket , MCA Songwriter ( s ) Elton John , Bernie Taupin Producer ( s ) Chris Thomas Elton John singles chronology `` Healing Hands '' ( 1989 ) ``
Sacrifice '' ( 1989 ) `` Club at the End of the Street '' ( 1990 ) `` Healing Hands '' ( 1989 ) `` Sacrifice '' ( 1989 ) `` Club at the End of the Street '' (
1990 ) `` Sacrifice '' is a ballad performed by musician Elton John . The lyrics are by Bernie Taupin and the music by John .
</item 2>

<item 3>
Sacrifice (song)
at 05 : 22 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 3>

<item 4>
Sacrifice (song)
000 Personnel ( edit ) Elton John : vocals , Roland RD - 1000 digital piano Davey Johnstone : electric guitar Romeo Williams : bass Jonathan Moffett : drums Guy
Babylon : keyboards Fred Mandel : keyboards Preceded by `` Words '' by The Christians French SNEP number - one single 26 May 1990 -- 9 June 1990 ( 3 weeks )
Succeeded by `` Bo le lavabo ( WC Kiss ) '' by Lagaf ' Preceded by `` Vogue '' by Madonna Eurochart Hot 100 number - one single 16 June 1990 -- 28 July 1990 ( 7
weeks ) Succeeded by `` U Ca n't Touch This '' by MC Hammer Preceded by `` World In Motion '' by Englandneworder UK number - one single 17 June 1990 -- 21 July
1990 ( 5 weeks ) Succeeded by `` Turtle Power '' by Partners in Kryme References ( edit ) ^ Jump up to : `` Elton John - Full Official Chart History '' .
Official Charts Company . Official Charts Company . Retrieved 20 January 2016 .
</item 4>

<item 5>
Sacrifice (song)
'' ( 1980 ) `` Dear God '' ( 1980 ) `` Whatever Gets You thru the Night '' ( 1981 ) `` Nobody Wins '' ( 1981 ) `` Loving You Is Sweeter Than Ever '' ( with Kiki
Dee , 1981 ) `` Blue Eyes '' ( 1982 ) `` Empty Garden ( Hey Hey Johnny ) '' ( 1982 ) `` Ball and Chain '' ( 1982 ) `` All Quiet on the Western Front '' ( 1982 )
`` I Guess That 's Why They Call It the Blues '' ( 1983 ) `` I 'm Still Standing '' ( 1983 ) `` Sad Songs ( Say So Much ) '' ( 1984 ) `` Passengers '' ( 1984 )
`` Nikita '' ( 1985 ) `` That 's What Friends Are For '' ( 1985 ) `` Wrap Her Up '' ( 1985 ) `` Take Me to the Pilot '' ( 1988 ) `` I Do n't Wanna Go on with
You Like That '' ( 1988 ) `` Town of Plenty '' ( 1988 ) `` Mona Lisas and Mad Hatters ( Part Two ) '' ( 1988 ) `` Healing Hands
</item 5>

<item 6>
Sacrifice (song)
Mona Lisas and Mad Hatters ( Part Two ) '' ( 1988 ) `` Healing Hands '' ( 1989 ) `` Sacrifice '' ( 1989 ) 1990s `` Club at the End of the Street '' ( 1990 ) ``
You Gotta Love Someone '' ( 1990 ) `` Do n't Let the Sun Go Down on Me '' ( 1991 ) `` The One '' ( 1992 ) `` Runaway Train '' ( 1992 ) `` The Last Song '' (
1992 ) `` Simple Life '' ( 1993 ) `` True Love '' ( 1993 ) `` Shakey Ground '' ( 1994 ) `` Ai n't Nothing Like the Real Thing '' ( 1994 ) `` Can You Feel the
Love Tonight '' ( 1994 ) `` Circle of Life '' ( 1994 ) `` Believe '' ( 1995 ) `` Made in England '' ( 1995 ) `` When the Money 's Gone '' ( 1995 ) `` You Can
Make History ( Young Again ) '' ( 1996 ) `` The Madness of King Scar '' ( 1997 ) `` Something About the Way You Look Tonight '' ( 1997 )
</item 6>

<item 7>
Sacrifice (song)
Thus , it became John 's first solo number - one single in the UK Singles Chart , remaining on the top spot for five weeks . With this re-release , Elton John
also got his first number one in France and stayed on the chart for 26 weeks . Track listings ( edit ) First release 12 '' single -- UK `` Sacrifice '' -- 5 :
07 `` Love Is a Cannibal '' ( From the Columbia Motion Picture Ghostbusters II ) -- 3 : 53 CD single -- U.S. `` Sacrifice '' -- 5 : 07 `` Love Is a Cannibal ''
( from the Columbia Motion Picture Ghostbusters II ) -- 3 : 53 `` Durban Deep '' Second release UK single `` Sacrifice '' -- 5 : 07 `` Healing Hands '' -- 4 :
22 Charts and sales ( edit ) Weekly charts ( edit ) Chart ( 1989 ) Peak position UK Singles Chart 55 U.S.
</item 7>

<item 8>
“Sacrifice” is a ballad by Elton John, with lyrics by Bernie Taupin, from the 1989 album *Sleeping with the Past*. Inspired by soul music, it portrays the end
of a marriage as “no sacrifice.” Initially released in 1989, it was reissued in 1990 as a double A-side with “Healing Hands,” becoming John’s first solo UK No.
1 and topping the chart for five weeks. It also reached No
</item 8>

<item 9>
Sacrifice (song)
Billboard Hot Adult Contemporary Tracks Chart ( 1990 ) Peak position Australian ARIA Singles Chart 7 Dutch Mega Top 100 Eurochart Hot 100 French SNEP Singles
Chart German Singles Chart 36 Irish Singles Chart New Zealand RIANZ Singles Chart 7 Norwegian Singles Chart Swiss Singles Chart 23 UK Singles Chart U.S.
Billboard Hot 100 18 Zimbabwe Singles Chart 6 Year - end charts ( edit ) Chart ( 1990 ) Rank Australian Singles Chart 47 Dutch Top 40 11 UK Singles Charts
Certifications and sales ( edit ) Country Certification Date Sales certified Physical sales France Silver 200,000 380,000 UK Platinum 1 September 1990 600,000
Personnel ( edit ) Elton John : vocals ,
</item 9>

<item 10>
Sacrifice (song)
1972 ) `` Crocodile Rock '' ( 1972 ) `` Elderberry Wine '' ( 1972 ) `` Daniel '' ( 1972 ) `` Teacher I Need You '' ( 1973 ) `` Funeral for a Friend / Love Lies
Bleeding '' ( 1973 ) `` Saturday Night 's Alright for Fighting '' ( 1973 ) `` Goodbye Yellow Brick Road '' ( 1973 ) `` Step into Christmas '' ( 1973 ) `` Candle
in the Wind '' ( 1974 ) `` Bennie and the Jets '' ( 1974 ) `` Harmony '' ( 1974 ) `` Do n't Let the Sun Go Down on Me '' ( 1974 ) `` The Bitch Is Back '' ( 1974
) `` Lucy in the Sky with Diamonds '' ( 1974 ) `` Philadelphia Freedom '' ( 1975 ) `` I Saw Her Standing There '' ( 1975 ) `` Someone Saved My Life Tonight '' (
1975 ) `` Island Girl '' ( 1975 ) `` Grow Some Funk of Your Own '' ( 1976 ) `` I Feel Like a Bullet ( In the Gun of Robert Ford ) '' ( 1976 ) `` Pinball Wizard
'' (
</item 10>

<item 11>
Sacrifice (song)
( In the Gun of Robert Ford ) '' ( 1976 ) `` Pinball Wizard '' ( 1976 ) `` Do n't Go Breaking My Heart '' ( 1976 ) `` Cage the Songbird '' ( 1976 ) `` Sorry
Seems to Be the Hardest Word '' ( 1976 ) `` Bite Your Lip ( Get Up and Dance ! ) '' ( 1977 ) `` Crazy Water '' ( 1977 ) `` The Goaldiggers Song '' ( 1977 ) ``
Ego '' ( 1978 ) `` Part - Time Love '' ( 1978 ) `` Song for Guy '' ( 1978 ) `` Are You Ready for Love '' ( 1979 ) `` Mama Ca n't Buy You Love '' ( 1979 ) ``
Johnny B. Goode '' ( 1979 ) 1980s `` Little Jeannie '' ( 1980 ) `` Sartorial Eloquence ( Do n't Ya Wanna Play This Game No More ? )
</item 11>

<item 12>
Sacrifice (song)
Jump up ^ `` UK certifications , database '' . Bpi . Retrieved 9 September 2008 . External links ( edit ) Lyrics of this song at MetroLyrics Elton John songs
1960s and 1970s `` Skyline Pigeon '' ( 1968 ) `` I 've Been Loving You '' ( 1968 ) `` Lady Samantha '' ( 1969 ) `` It 's Me That You Need '' ( 1969 ) `` Border
Song '' ( 1970 ) `` Rock and Roll Madonna '' ( 1970 ) `` From Denver to L.A. '' ( 1970 ) `` Take Me to the Pilot '' ( 1970 ) `` Your Song '' ( 1970 ) `` Friends
'' ( 1971 ) `` Levon '' ( 1971 ) `` Tiny Dancer '' ( 1972 ) `` Rocket Man '' ( 1972 ) `` Honky Cat '' ( 1972 ) `` I Think I 'm Going to Kill Myself '' ( 1972 )
`` Mona Lisas and Mad Hatters '' ( 1972 ) `` Crocodile Rock '' ( 1972 ) `` Elderberry Wine '' (
</item 12>

<item 13>
Sacrifice (song)
Awarded as The Best Song Retrieved from `` https://en.wikipedia.org/w/index.php?title=Sacrifice_(song)&oldid=833955469 '' Categories : 1989 singles 1990 singles
Disney songs Elton John songs European Hot 100 Singles number - one singles SNEP Top Singles number - one singles UK Singles Chart number - one singles Songs
with lyrics by Bernie Taupin Songs with music by Elton John Pop ballads Rock ballads Song recordings produced by Chris Thomas ( record producer ) 1989 songs MCA
Records singles The Rocket Record Company singles Music videos directed by Alek Keshishian Hidden categories : CS1 Dutch - language sources ( nl ) CS1 French -
language sources ( fr ) Webarchive template wayback links CS1 Norwegian - language sources ( no ) CS1 German - language sources ( de ) Articles with hAudio
microformats Use dmy dates from August 2010 Talk Contents About Wikipedia Dansk Español Français Italiano Nederlands Norsk nynorsk Polski Português Edit links
This page was last edited on 3 April 2018 , at 05 : 22 .
</item 13>

<item 14>
Sacrifice (song)
Official Charts Company . Official Charts Company . Retrieved 20 January 2016 . ^ Jump up to : `` Elton John singles , Billboard charts '' . allmusic .
Retrieved 9 September 2008 . Jump up ^ `` '' Sacrifice `` , Australian Singles Chart '' . australian - charts . Retrieved 13 December 2007 . Jump up ^ `` ''
Sacrifice `` , Dutch Mega Top 100 '' ( in Dutch ) . dutchcharts . Retrieved 11 April 2010 . Jump up ^ `` '' Sacrifice `` , French Singles Chart '' ( in French )
. lescharts . Retrieved 13 December 2007 . Jump up ^ German Singles Chart Charts-surfer.de Archived 8 January 2009 at the Wayback Machine . ( Retrieved 9
September 2008 ) Jump up ^ `` Irish Single Chart , database '' . irishcharts . Retrieved 9 September 2008 . Jump up ^ `` '' Sacrifice '' New Zealand Singles
Chart `` . charts.org.nz . Retrieved 11 April 2010 .
</item 14>

<item 15>
Sacrifice (song)
'' ( 1997 ) `` Something About the Way You Look Tonight '' ( 1997 ) `` Candle in the Wind 1997 '' ( 1997 ) `` Written in the Stars '' ( 1999 ) 2000s `` I Want
Love '' ( 2001 ) `` This Train Do n't Stop There Anymore '' ( 2002 ) `` Original Sin '' ( 2002 ) `` Are You Ready for Love '' ( 2003 ) `` Ghetto Gospel '' (
2005 ) `` Electricity '' ( 2005 ) `` The Bridge '' ( 2006 ) `` Joseph , Better You than Me '' ( 2008 ) `` Tiny Dancer ( Hold Me Closer ) '' ( 2009 ) Related
articles Albums discography Videography Book : Elton John Category : Elton John Ivor Novello Awards -- Best Song Musically and Lyrically 1960s She 's Leaving
Home ( 1968 ) 1970s Where Do You Go To ( My Lovely ) ? ( 1970 ) Something ( 1971 ) Do n't Let It Die ( 1972 ) Without You ( 1973 ) Daniel ( 1974 ) Streets
</item 15>

<item 16>
Sacrifice (song)
charts.org.nz . Retrieved 11 April 2010 . Jump up ^ `` '' Sacrifice `` , Norwegian Singles Chart '' ( in Norwegian ) . norwegiancharts . Retrieved 13 December
2007 . Jump up ^ `` '' Sacrifice `` , Swiss Singles Chart '' ( in German ) . hitparade . Retrieved 13 December 2007 . Jump up ^ * Zimbabwe . Kimberley , C.
Zimbabwe : singles chart book . Harare : C. Kimberley , 2000 Jump up ^ `` 1990 Australian Singles Chart '' . aria . Retrieved 3 September 2008 . Jump up ^ ``
Single top 100 over 1990 '' ( pdf ) ( in Dutch ) . Top40 . Retrieved 12 April 2010 . Jump up ^ Music Week Year - end Charts , pub . January 1991 Jump up ^ ``
French certifications , database '' ( in French ) . infodisc . Archived from the original on 30 November 2007 . Retrieved 9 September 2008 . Jump up ^ `` UK
certifications , database '' .
</item 16>

<item 17>
Sacrifice (song)
) Babylon ( 2001 ) Walk On ( 2002 ) The Other Side ( 2003 ) Leave Right Now ( 2004 ) Dry Your Eyes ( 2005 ) Suddenly I See ( 2006 ) Elusive ( 2007 ) Love Is a
Losing Game ( 2008 ) One Day Like This ( 2009 ) 2010s The Fear ( 2010 ) Becoming a Jackal ( 2011 ) The A Team ( 2012 ) Next to Me ( 2013 ) Strong ( 2014 ) Take
Me to Church ( 2015 ) Was n't Expecting That ( 2016 ) Black Man in a White World ( 2017 ) * Awarded as The Best Song Retrieved from ``
https://en.wikipedia.org/w/index.
</item 17>

<item 18>
Sacrifice (song)
Die ( 1972 ) Without You ( 1973 ) Daniel ( 1974 ) Streets of London * ( 1975 ) Do n't Cry for Me Argentina ( 1978 ) Baker Street ( 1979 ) 1980s The Logical Song
( 1980 ) Woman in Love ( 1981 ) Memory ( 1982 ) Have You Ever Been in Love ( 1983 ) Every Breath You Take ( 1984 ) Against All Odds ( 1985 ) Nikita ( 1986 ) Do
n't Give Up ( 1987 ) Something Inside So Strong ( 1988 ) They Dance Alone ( 1989 ) 1990s The Living Years ( 1990 ) Sacrifice ( 1991 ) The Whole of the Moon (
1992 ) Why ( 1993 ) If I Ever Lose My Faith in You ( 1994 ) Think Twice ( 1995 ) Common People ( 1996 ) Too Much Love Will Kill You ( 1997 ) Paranoid Android (
1998 ) Believe ( 1999 ) 2000s Strong ( 2000 ) Babylon ( 2001 ) Walk On ( 2002 ) The Other Side (
</item 18>

<item 19>
Sacrifice (song)
The song is beloved by both John and Bernie Taupin and deemed a bookend of sorts to their first hit `` Your Song '' . Taupin has said he is surprised he wrote
it , and said in an interview , `` I think ' Sacrifice ' is one of the best songs we 've written . '' The song is not a typical love song , but rather a song
about a breakup of a marriage where the loss of the relationship is `` no sacrifice . '' Although the single was successful , Elton John did not tour Europe in
both 1989 -- 1990 to support the Sleeping with the Past album ( with the exception of one appearance in Knebworth Park on 30 June 1990 ) touring only in the
U.S. and Australia . The 1989 European tour was , instead , in support of the Reg Strikes Back album , with no material representing Sleeping with the Past . In
all shows that were done to support Sleeping with the Past in 1989 -- 1990 , Elton played this song solo on his Roland RD - 1000 Digital Piano .
</item 19>

<item 20>
Sacrifice (song)
Music video ( edit ) The video , which follows the song 's lyrics , portrays a man and woman having problems in their relationship after being married and
raising a daughter . After they go their separate ways , the man raises his daughter alone . The video was directed by Alek Keshishian and it had Yasmeen Ghauri
and Chris Isaak in it . The version used in the promo video is slightly sped up compared to the album version . The result is a higher pitched vocal and shorter
length time . The video was filmed in Los Angeles in 1989 , and was the second video made after Elton rejected a version from Ken Russell . Chart performance (
edit ) Sacrifice was initially released as a single in 1989 , but stalled at # 55 in the UK charts and at # 18 in the US charts in March 1990 . In mid-1990
English DJ Steve Wright began playing the song on BBC Radio 1 , soon followed by many more radio DJs . The song was then re-released as a double A-side single ,
along with `` Healing Hands '' , and reached # 1 in the UK in June 1990 .
</item 20>
=== END ITEM id=f0c2949c079f8f56 ===
