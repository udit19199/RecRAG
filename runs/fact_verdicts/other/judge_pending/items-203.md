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

=== ITEM id=69c07cddcb506990 ===
Gold sentences and facts:
Sentence 0: A defensive three - second violation , also known as illegal defense , is a basketball rules infraction in the National Basketball Association ( NBA ) introduced in the 2001 -- 2002 season . It is assessed when a member of the defending team spends more than three seconds in the free throw lane ( also known as the 16 - foot lane , or colloquially as `` in the paint '' ) while not actively guarding an opponent . To be considered actively guarding , a defender must be within arm 's length of an opponent and in a guarding position . A three - second count is suspended if :
  Fact 0.0: A defensive three-second violation is also known as illegal defense.
  Fact 0.1: A defensive three-second violation is a basketball rules infraction in the National Basketball Association (NBA).
  Fact 0.2: The defensive three-second rule was introduced in the 2001-2002 season.
  Fact 0.3: A defensive three-second violation is assessed when a member of the defending team spends more than three seconds in the free throw lane while not actively guarding an opponent.
  Fact 0.4: The free throw lane is also known as the 16-foot lane.
  Fact 0.5: The free throw lane is colloquially known as 'in the paint'.
  Fact 0.6: To be considered actively guarding, a defender must be within arm's length of an opponent.
  Fact 0.7: To be considered actively guarding, a defender must be in a guarding position.
  Fact 0.8: A three-second count is suspended under conditions listed after the word 'if'.

Retrieved items:
<item 1>
2017–18 NBA season
The previous record of 206 three - pointers was set by Eric Gordon last year . For the first time since the 1996 - 97 NBA season , two teams played their last
game against each other for the 8th and final spot in the playoffs . The Minnesota Timberwolves defeated the Denver Nuggets 112 - 106 in overtime to clinch the
final playoff seed in the west . This also ended Minnesota 's 13 - year drought without a playoff appearance having last played in 2003 - 04 season . On April 6
, 2018 , LeBron James became youngest player to score 31,000 career points at 33 years and 97 days and the 7th player in NBA history to do so . He achieved the
record by finishing 44 points , 11 rebounds , and 11 assists in a losing effort against Philadelphia 76ers , 132 - 130 . On April 11 , 2018 , Markelle Fultz
became the youngest player in NBA history to record a triple - double at 19 years and 317 days old .
</item 1>

<item 2>
2017–18 NBA season
NBA.com . Turner Sports Interactive , Inc . February 13 , 2016 . Retrieved June 21 , 2017 . Jump up ^ `` A first look at the NBA 's refreshed logo '' . NBA.com.
6 July 2017 . Retrieved 12 July 2017 . Jump up ^ Feldman , Dan . `` NBA moves up trade deadline , reduces timeouts '' . sports.yahoo.com . Yahoo ! Sports .
Retrieved 12 July 2017 . Jump up ^ Ward - Henninger , Colin . `` NBA moves trade deadline to before All - Star Game , reduces amount of timeouts '' .
CBSSports.com . CBS Sports . Retrieved 12 July 2017 . Jump up ^ Brown , Maury . `` NBA Makes Sweeping Pace - Of - Play Changes ; MLB Likely Next '' . Forbes.com
. Forbes . Retrieved 12 July 2017 . Jump up ^ Dauster , Rob ( April 27 , 2017 ) . `` D - League salaries , two - way contracts increase NBA Draft early entries
'' .
</item 2>

<item 3>
2017–18 NBA season
Informally dubbed as the `` Zaza Pachulia rule '' . Also , officials can now assess if a player is in a shooting motion when determining if a perimeter foul is
a shooting or a common foul . The type of foul will be determined on the sequencing of the player 's movement if the foul happens before or after the player
starts a shooting motion . Additionally , they can also assess an offensive foul if an offensive player intentionally lunges into the defender or locks arms to
create contact , a rule informally dubbed as the `` Harden rule '' . On September 28 , 2017 , the NBA board of governors approved the changes to the draft
lottery system to discourage teams from losing on purpose . Starting with the 2018 -- 19 NBA season , the teams with the three worst records will have equal
odds at the # 1 pick . In addition , the revised draft lottery will consist of selecting the top four teams instead of the usual three that occurred for over
two decades . The approval for the change was nearly unanimous , with only the Oklahoma City Thunder voting against the change and the Dallas Mavericks
abstaining from voting .
</item 3>

<item 4>
Super Bowl XXXVII
Officials ( edit ) Referee : Bill Carollo # 63 second Super Bowl ( XXXI as side judge ) Umpire : Ed Coukart # 71 second Super Bowl ( originally alternate for
XXXII , but entered game when Jim Quirk was injured ) Head Linesman : Dale Williams # 8 third Super Bowl ( XX , XXVI ) Line Judge : Mark Steinkerchner # 84
first Super Bowl Side Judge : Rick Patterson # 15 first Super Bowl Field Judge : Tom Sifferman # 118 first Super Bowl Back Judge : Don Carey # 126 first Super
Bowl Replay Official : Rex Stuart Video Operator : Mike Wimmer Notes and references ( edit ) Jump up ^ DiNitto , Marcus ( January 25 , 2015 ) . `` Super Bowl
Betting History -- Underdogs on Recent Roll '' . The Linemakers . Sporting News . Retrieved February 4 , 2015 . Jump up ^ `` Super Bowl History '' . Vegas
Insider . Retrieved February 4 , 2015 . Jump up ^ `` Super Bowl Winners '' . NFL.com . Retrieved February 4 , 2015 .
</item 4>

<item 5>
2017–18 NBA season
The regular season started eight days earlier than the previous season . This move by the NBA aims for fewer `` back - to - back '' games , even fewer than the
previous season which had already reached an all - time low to help address teams that are `` resting '' their superstars . The NBA decreased the maximum number
of timeouts in a regulation game from 18 to 14 . The three team timeouts during the last two minutes of the game were also decreased to two per team in the last
three minutes to improve the flow and pace of the game . The trade deadline was moved from four days after the NBA All - Star Game to ten days before it , so
teams can settle their rosters before the All - Star break . Free - throw shooters will be assessed a delay - of - game violation if they venture outside of the
three - point line in between attempts . The NBA also added two - way contracted players , signifying an increasing partnership between the NBA and the newly
branded NBA G League . Referees can now assess dangerous closeouts of defenders to jump shooters with little space to land for a technical or a flagrant foul .
</item 5>

<item 6>
Defensive three-second violation
corners Motion Princeton Run and gun Grinnell System Nellie Ball Small ball Triangle Defense 1 - 2 - 1 - 1 1 -- 3 -- 1 2 -- 3 zone Amoeba Box - and - one Double
team Full - court press Hack - a-Shaq Jordan Rules Line Man - to - man Match - up zone Triangle - and - two Zone Equipment Backboard Ball Breakaway rim Court
Half court Key Net Possession arrow Whistle Clothing Basketball sleeve Finger sleeve Air Jordan Chuck Taylor All - Stars Miscellaneous 100 - point scorers 50 --
40 -- 90 club AAU All - Americans AAU champions Mikan Drill Player tracking Shootaround Tip drill Winning streaks This basketball - related article is a stub .
You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Defensive_three-second_violation&oldid=803130800 ''
Categories : Basketball penalties Basketball stubs Hidden categories : Wikipedia articles needing clarification from November 2015 All stub articles Talk About
Wikipedia Français Edit links This page was last edited on 30 September 2017 , at 17 : 04 . About Wikipedia
</item 6>

<item 7>
2017–18 NBA season
`` D - League salaries , two - way contracts increase NBA Draft early entries '' . CollegeBasketballTalk . Retrieved September 20 , 2017 . Jump up ^ Mahoney ,
Brian . `` NBA referees can rule closeouts as flagrants or technical fouls '' . NBA.com . Retrieved September 22 , 2017 . Jump up ^ Bushnell , Henry . `` The
NBA is cracking down on dangerous Zaza-esque closeouts '' . sports.yahoo.com . Retrieved September 22 , 2017 . Jump up ^ Boone , Kyle ( September 22 , 2017 ) .
`` The NBA is finally cracking down on James Harden 's foul - drawing antics '' . CBSSports.com . Retrieved October 4 , 2017 . Jump up ^ `` NBA implementing '
Zaza Pachulia , ' ' James Harden ' rules '' . NBCSports.com . September 21 , 2017 . Retrieved October 4 , 2017 . Jump up ^ `` NBA Board Of Governors Approves
Changes To Draft Lottery System '' . NBA.com .
</item 7>

<item 8>
Monday Night Football
For NFL telecasts in 2006 and 2007 , a dark gray , metallic scorebug was used , located in an unorthodox placement at the center of the bottom of the screen .
For the 2008 season , a new graphics scheme was introduced that was built around a new display known as the `` dashboard '' ; the scoreboard , which now took
the form of a horizontal bar , was mounted in a dedicated area spanning across the bottom the screen . All lower - third graphics were also displayed within the
dashboard , replacing the scorebar when in use . For the 2009 and 2010 seasons , a revamped version of the 2008 design was used , incorporating a new , metallic
silver design . Timeout indicators were added to the score bar in Week 4 of the 2009 season . For the 2009 season only , a `` 40th anniversary '' logo was
incorporated into the bar in celebration of Monday Night Football 's 40th season . The `` silver '' graphics scheme would later be adopted by other ESPN
properties , such as its college football games in December 2009 .
</item 8>

<item 9>
American League
Most umpires made the switch to the inside protector , led by Don Denkinger in 1975 and Jim Evans the next year , although several did not , including Bill
Haller , Lou DiMuro , George Maloney , and Jerry Neudecker , who became the last MLB umpire to use the outside protector in 1985 . In 1994 , the league , along
with the National League , reorganized again , into three divisions ( East , West , and Central ) and added a third round to the playoffs in the form of the
American League Division Series , with the best second - place team advancing to the playoffs as a wild - card team , in addition to the three divisional
champions . In 1998 , the newly franchised Tampa Bay Devil Rays joined the league , and the Arizona Diamondbacks joined the National League : i.e. , each league
each added a fifteenth team . An odd number of teams per league meant that at least one team in each league would have to be idle on any given day , or
alternatively that odd team out would have had to play an interleague game against its counterpart in the other league .
</item 9>

<item 10>
Super Bowl XXXIX
Officials ( edit ) Referee : Terry McAulay # 77 first Super Bowl Umpire : Carl Paganelli # 124 first Super Bowl Head Linesman : Gary Slaughter # 30 first Super
Bowl Line Judge : Mark Steinkerchner # 84 second Super Bowl ( XXXVII ) Field Judge : Tom Sifferman # 118 third Super Bowl ( XXXVII , XXXVIII ) Side Judge : Rick
Patterson # 15 second Super Bowl ( XXXV ) Back Judge : Tony Steratore # 112 first Super Bowl Alternate Referee : Ed Hochuli # 85 ( referee for XXXII , XXXVIII )
Alternate Umpire : Garth DeFelice # 53 Alternate Field Judge : Larry Rose # 128 Notes and references ( edit ) Jump up ^ DiNitto , Marcus ( January 25 , 2015 ) .
`` Super Bowl Betting History -- Underdogs on Recent Roll '' . Sporting News . Retrieved February 4 , 2015 . Jump up ^ `` Super Bowl History '' . Vegas Insider
. Retrieved February 4 , 2015 .
</item 10>

<item 11>
Super Bowl XXXVII
Game Summary ( edit ) First quarter ( edit ) The Raiders had a great chance to score a touchdown early in the game after cornerback Charles Woodson intercepted
Buccaneers quarterback Brad Johnson 's pass on the third play of the game and returned it 12 yards to the Tampa Bay 36 - yard line . However , six plays later ,
Tampa Bay defensive end Simeon Rice sacked Raiders quarterback Rich Gannon on third down , forcing Oakland to settle for kicker Sebastian Janikowski 's 40 -
yard field goal to give them a 3 -- 0 lead . Buccaneers kick returner Aaron Stecker returned the ensuing kickoff 27 yards to the 29 - yard line , then appeared
to fumble the ball . Although the officials initially ruled that the ball was recovered by Oakland 's Eric Johnson , the play was reviewed by instant replay and
the fumble was overturned , and thus Tampa Bay retained possession . It showed that both of Stecker 's knees were down and the ball did n't come loose until it
hit the ground . Gruden and Stecker appeared upset at having to use a challenge so early in a game , when they both believed Stecker was clearly down .
</item 11>

<item 12>
Monday Night Football
A permanent score bug would not be introduced until 1997 . 1997 -- 2005 ( edit ) Monday Night Football began using a score bug in 1997 , the second network to
do so after Fox introduced the first regular on - screen scoring bug when it began airing NFL games in 1994 . Prior to this , the graphics package was limited ,
but followed a basic `` ketchup and mustard '' color scheme of red and yellow . The first scorebug included team names , scores , time remaining , and displayed
which quarter the game was in . This design was used through the 1998 season . ABC hosted Super Bowl XXXIV for 1999 , and updated its graphics package to more
closely resemble those of sister cable network ESPN . ABC began using extended abbreviations for team names ( for example , `` TENN '' , `` VIKES '' , `` PACK
'' , and `` FINS '' instead of `` TEN '' , `` MIN '' , `` GB '' , and `` MIA '' ) , as four - letter and five - letter abbreviations were used on ESPN coverage
. The result was a larger scorebug with a more conventional font .
</item 12>

<item 13>
NBC Sunday Night Football
It was effectively the first time the network used permanent time / score boxes throughout any of their sports broadcasts outside of Olympic Games broadcasts ,
where permanent scoring displays were compulsory ; prior to 2006 , the network continued the previous mode of presenting the scores on - screen for a short time
every few minutes or so , a method common in American sports broadcasting until Fox introduced constant scoring displays in 1994 . NBC 's game telecasts use the
same type of horizontal bottom - screen scoreboard that Monday Night Football used in the 2005 NFL season ( and was subsequently used by ABC Sports until its
rebranding in August 2006 ) . After its debut , the graphics also began to be phased in across other NBC Sports properties , including its coverage of Notre
Dame football and the annual Bayou Classic game ( which uses exactly the same graphics used on SNF broadcasts ) , National Hockey League coverage ( which uses
the SNF graphics but with a scoreboard on the top ) , and tennis and golf ( which use a modified version influenced by the look , but with bolder text for
readability purposes ) . NBC 's Olympics coverage continues to use a different package mixed between NBC 's graphics and those of the IOC 's world feed .
</item 13>

<item 14>
Super Bowl XXXVII
However , on third down , Buccaneers safety Dexter Jackson intercepted Gannon 's pass at the 40 - yard line and returned it 9 - yards to near midfield . Then
nine plays after the turnover , Gramatica kicked his second field goal from 43 yards to give Tampa Bay a 6 -- 3 lead . Jackson intercepted another pass on the
Raiders ' next drive and returned it 25 yards to Oakland 's 45 - yard line , making Jackson the first player ever to record two interceptions in the first half
of the Super Bowl . However , the Buccaneers were unable to take advantage of the turnover and were forced to punt . Fortunately for Tampa Bay , they got a big
assist from their punter Tom Tupa , who managed to pin Oakland all the way back at their own 11 - yard line with his punt . The Raiders could not move the ball
either , losing 1 yard on 3 plays with their ensuing drive . Tampa Bay punt returner Karl Williams then returned Shane Lechler 's punt 25 yards , giving the
Buccaneers great field position at Oakland 's 27 - yard line .
</item 14>

<item 15>
Defensive three-second violation
The offense receives one free throw and retains possession of the ball . Prior to the 2001 -- 2002 NBA season , any form of zone defense was considered an
illegal defense violation and resulted in a warning on the first violation and then a technical foul for any subsequent violations . However , the defensive
three - second violation makes it difficult for NBA defenses to play zone , since zone defenses usually position a player in the middle of the key to stop
penetration . The Philippine Basketball Association used to follow the illegal defense rule until the 2003 PBA season when it was abolished . The high school
game does not use this rule , nor does European basketball . The WNBA started using it in 2013 .
</item 15>

<item 16>
Defensive three-second violation
Defensive three - second violation - Wikipedia Defensive three - second violation Jump to : navigation , search A defensive three - second violation , also
known as illegal defense , is a basketball rules infraction in the National Basketball Association ( NBA ) introduced in the 2001 -- 2002 season . It is
assessed when a member of the defending team spends more than three seconds in the free throw lane ( also known as the 16 - foot lane , or colloquially as `` in
the paint '' ) while not actively guarding an opponent . To be considered actively guarding , a defender must be within arm 's length of an opponent and in a
guarding position . A three - second count is suspended if : a player is in the act of shooting there is a loss of team control the defender is actively
guarding an opponent the defender clears the painted area it is imminent the defender will become legal In addition , a player guarding an opponent with the
ball may be in the paint without actively guarding the opponent . The team committing a defensive three - second violation is assessed a team technical foul .
The offense receives one free throw and retains possession of the ball .
</item 16>

<item 17>
NBC Sunday Night Football
Then the banner returns to normal and show the change in the team 's score . Additionally ( beginning with Week 9 ) , timeout indicators were added below each
team 's respective scores . For the 2010 season , the timeout indicators were changed to three white trapezoids below the team abbreviations , and the play
clock was moved from above the team in possession of the football to above the game clock ( for the final two minutes of regulation and if necessary , overtime
) . The down markers also changed in 2010 , which is now featuring the team logo next to the down marker . 2012 -- 14 ( edit ) The scoring banner used from 2012
to 2014 , starting with the 2011 NFL Wild Card playoffs to Week 17 of the 2014 NFL regular season . Notice the addition of timeout indicators at the bottom ,
and the cleaner and larger looking font in the team 's initials .
</item 17>

<item 18>
Defensive three-second violation
The WNBA started using it in 2013 . References ( edit ) Jump up ^ NBA Official Rules ( 2009 - 2010 ) Rule 10 , Section VII , B. Retrieved July 25 , 2010 Jump up
^ NBA Official Rules ( 2009 - 2010 ) Rule 10 , Section VII , D. Retrieved July 25 , 2010 Jump up ^ NBA Official Rules ( 2009 - 2010 ) Rule 10 , Section VII , E.
Retrieved July 25 , 2010 Jump up ^ NBA Official Rules ( 2009 - 2010 ) Rule 10 , Section VII , Penalty . Retrieved July 25 , 2010 Jump up ^ Blinebury , Fran (
June 8 , 2006 ) . `` Rule changes have NBA back in the fast lane '' . Houston Chronicle . Retrieved July 26 , 2010 . Jump up ^
http://www.sportingcharts.com/dictionary/nba/defensive-three-second-violation.aspx Jump up ^ Cruz , Agnes ( January 24 , 2003 ) . `` PBA get fresh look this
season '' . Arab News .
</item 18>

<item 19>
Defensive three-second violation
`` PBA get fresh look this season '' . Arab News . Retrieved January 13 , 2014 . Jump up ^ `` WNBA Announces Rules Changes for 2013 Season '' . WNBA . Retrieved
Dec 16 , 2012 . Basketball ( outline ) General topics History of basketball James Naismith Variations of basketball Leagues Statistics Glossary of terms Index
of articles Rules Bonus Jump ball Officials Turnover Violation 3 seconds Offense Defense 5 seconds Basket interference Carrying Double dribble Goaltending Shot
clock Traveling Foul Flagrant Personal Technical Game play Air ball Alley - oop Assist Backboard shattering Ball hog Block Buzzer beater Cherry picking Dribble
Crossover Dunk Euro step Fadeaway Fast break Fly Flop Jump shot Layup Finger roll Field goal Four - point play Free throw Hook shot Moves Pick and roll
Positions Posterized Playbook Rebound Point Screen Back screen Slashing Steal Three - pointer Three - point play Uncontested shot Strategy General Sixth man
Offense Continuity offense Flex Shuffle UCLA High Post Wheel Dribble drive motion Four corners Motion Princeton Run and gun Grinnell System Nellie Ball Small
ball Triangle Defense 1
</item 19>

<item 20>
NBC Sunday Night Football
Additionally , the play clock appeared directly above the game clock throughout the entire game . Beginning with the 2014 Hall of Fame Game on August 3 , 2014 ,
the play clock was moved to the right side , next to the down / yardage graphic , of the bottom - screen score banner , which itself remained in the 4 : 3 safe
area . In addition , beginning with the NFL Kickoff Special on September 4 , 2014 , an electronic green - colored line - of - scrimmage marker was added to the
virtual on - field graphic . NBC 's Sunday Night Football was also the last of the five NFL broadcast partners to switch to a full 16 : 9 letterbox presentation
on its 4 : 3 standard - definition feed , a downscaled version of the HD feed 's native 16 : 9 format ( utilizing the Active Format Description # 10 flag ) ,
following Fox ( 2010 ) , ESPN 's Monday Night Football ( 2011 ) , NFL Network 's Thursday Night Football ( 2012 ) and CBS ( 2013 ) . Some of the graphics were
also re-positioned .
</item 20>
=== END ITEM id=69c07cddcb506990 ===

=== ITEM id=3ac174f8f0dd5a29 ===
Gold sentences and facts:
Sentence 0: "Grow Some Funk of Your Own" is a song by Elton John.
  Fact 0.0: 'Grow Some Funk of Your Own' is a song by Elton John.
Sentence 1: Sir Elton Hercules John, (born Reginald Kenneth Dwight; 25 March 1947), is an English singer, pianist, and composer.
  Fact 1.0: Sir Elton Hercules John was born Reginald Kenneth Dwight.
  Fact 1.1: Sir Elton Hercules John was born on 25 March 1947.
  Fact 1.2: Sir Elton Hercules John is an English singer.
  Fact 1.3: Sir Elton Hercules John is an English pianist.
  Fact 1.4: Sir Elton Hercules John is an English composer.
Sentence 2:  John owned Watford Football Club from 1976 to 1987, and 1997 to 2002.
  Fact 2.0: Elton John owned Watford Football Club from 1976 to 1987.
  Fact 2.1: Elton John owned Watford Football Club from 1997 to 2002.

Retrieved items:
<item 1>
Grow Some Funk of Your Own
"Grow Some Funk of Your Own" is a song by Elton John.

 It was released as a single in 1976 and comes from his album "Rock of the Westies".

 It shared its A-side status with "I Feel Like a Bullet (In the Gun of Robert Ford)".

 The song is considered to be one of John's heavier rock songs.

 The song went to #14 on the "Billboard" Hot 100, but in Britain broke a five-year run of successful singles by failing to reach the Top 50 despite extensive
radio play.

 Although the singles chart listed only "Funk" and not "Bullet", the latter song was given equal billing in later "Billboard" singles chart books.
</item 1>

<item 2>
The Studdogs
The band was signed by Orange Recordings in Los Angeles and toured all over the country, sharing bills with the Demolition Doll Rods, Bob Log III, The
Fleshtones, and Immortal Lee County Killers and a one-time show with the Suicide Girls Burlesque Tour in Orlando.

 While in the Studdogs, Rich Evans began promoting concerts under the tag "Mutiny Productions".

 He now heads the independent "Florida's Dying" label, promoting and releasing material from the Florida-underground music scene.

 Kyle Justin joined the band on drums in early 2002 to replace Jason, who was moving to Texas.

 Kyle vacated his position as drummer in 2003 to pursue a music career in Los Angeles.

 Eric Gebhardt left the band in 2005 to pursue a solo career under the alias Red Mouth.
</item 2>

<item 3>
The Happenings
The Happenings are a pop music group that originated in the 1960s.

 Members of the original group, created in the spring of 1961 and initially called "The Four Grads" because all had just graduated from high school in Paterson,
New Jersey, were Bob Miranda, David Libert, Tom Giuliano, and Ralph DiVito.

 In 1968 DiVito was replaced by Bernie LaPorta and Lenny Conforti also joined to play drums in the touring band.

 Both LaPorta and Conforti took a hiatus from the northern New Jersey band, The Emerald Experience, to play and tour with The Happenings.

 That lineup performed mostly at colleges and universities until 1970, when Libert left the band to manage other groups, including George Clinton and
Parliament-Funkadelic, Living Colour, Brian Auger, Vanilla Fudge, The Runaways (Cherie Currie, Joan Jett, Lita Ford), Mother's Finest, Alice Cooper and Evelyn
"Champagne" King.
</item 3>

<item 4>
Afrodiziak
Afrodiziak was a British singing group composed of Caron Wheeler, Claudia Fontaine, and later Naomi Thompson, that was active in the 1980s.

 As a duo, Wheeler and Fontaine were best known for performing backing vocals on The Jam's final single "Beat Surrender" in 1982 (with whom they also performed
on their final tour) and Elvis Costello's 1983 album "Punch the Clock", especially its single, the international hit "Everyday I Write the Book".

 After the addition of a third member, Naomi Thompson, they went on to sing for acts such as Heaven 17 and Howard Jones.

 Afrodiziak performed backing vocals on the hit single Free Nelson Mandela, including the a cappella intro, staging it at The Tube (Channel4) in March 1984.

 Heaven 17's 1984 album, "How Men Are", featured them prominently, especially on the singles "Sunset Now" and "And That's No Lie".
</item 4>

<item 5>
South Liverpool F.C.
South Liverpool Football Club is a football club based in Liverpool, England, founded as a phoenix club of a club of the same name.

 They are currently members of the West Cheshire League Division One and play at Jericho Lane in Otterspool.

 The club's colours are white shirts, black shorts and red socks.
</item 5>

<item 6>
Blitz Kids
The Blitz Kids were a group of young people who frequented the weekly Blitz club-night in Covent Garden, London in 1979-80, and are credited with launching the
New Romantic subcultural movement.

 It was Andrew Czezowski (Ex manager of The Damned) and Susan Carrington who went on to start The Roxy club with Barry Jones that introduced Steve Strange and
Rusty Egan to the Blitz in Covent Garden, which started the New Romantic Movement.

 Among the many attendees were Rusty Egan, Steve Strange, Boy George, Marilyn, Alice Temple, Perri Lister, Princess Julia, Philip Sallon, Carl Teper and Martin
Degville (later to be the frontman of Tony James' Sigue Sigue Sputnik).

 Crucially, the club lay between two art colleges (St Martin's School and Central School) and became a testbed for student fashion designers who set London
ablaze during the 1980s.
</item 6>

<item 7>
The V.I.P.s (band)
The V.I.P.s were a British R&B musical ensemble formed in Carlisle, Cumberland, (North West England) in late 1963, out of an earlier outfit known as The
Ramrods, who had formed in Carlisle in 1960.

 After a change of personnel in April 1967, the band changed their name to "Art", and released the album "Supernatural Fairy Tales".

 They also participated to a psychedelic bizarre album called "Featuring The Human Host And The Heavy Metal Kids" by a collective known as Hapshash and the
Coloured Coat, formed by Guy Stevens and an influential British graphic design and avant-garde musical partnership between Michael English and Nigel Waymouth.

 The musicians involved in that project were Mike Harrison on keys and vocals, Luther Grosvenor on guitars, Greg Ridley on bass and Mike Kellie on drums, as
well as performances by Stevens, English and Waymouth.

 It was the first time that the term "heavy metal" was ever used in music, even though that album had nothing to do with heavy metal music, being closer to
psychedelic music.
</item 7>

<item 8>
Knitting Factory Records
Knitting Factory Records is an independent American music label that is notable for promoting a variety of artists, including the music of deceased Nigerian
political activist Fela Kuti.

 The label promotes a variety of music artists including Ages and Ages, Ash Black Bufflo, Cuong Vu, Graham Haynes, Femi Kuti, Gary Lucas, Lumerians, Thomas
Chapin, Patrolled By Radar, Joe Morris, Rachid Taha, Seun Kuti, and Shilpa Ray and her Happy Hookers.
</item 8>

<item 9>
Go Too
Go Too (1977) is Go's third album.

 Go was founded by Stomu Yamashta, Steve Winwood and Michael Shrieve.

 For this album, Jess Roden replaced Steve Winwood (who had left the group).

 The style of the music became modified accordingly.

 In addition, Linda Lewis was hired as a singer.

 Together with Paul Jackson, Jr. and the orchestra of Martyn Ford the album unified various soundscapes.
</item 9>

<item 10>
Beasts of Bourbon
The Cramps-influenced swamp-rock of old had been discarded for a more adventurous slab of gutbucket blues and avant-garde weirdness.

 Perkins' voice had matured into an authentic blues growl".

 Their fifth studio album, "Gone" (January 1997), reached the Top 50 ARIA Albums Chart.

 Their seventh studio album, ""Little Animals" (21 April 2007) on Albert Productions, which also peaked into the Top 50.
</item 10>

<item 11>
Firm Biz
"Firm Biz" is the first single by the Hip hop supergroup The Firm from their singular collaborative LP "The Album".

 The song was produced by L.E.S, who based the song's track on a sample of Teena Marie's 1981 hit "Square Biz".

 "Firm Biz" also features a chorus performed by former En Vogue singer Dawn Robinson, reworked from the "Square Biz" chorus.

 AZ raps the first verse of the song, Nas the second, and Foxy Brown the third and final verse.

 The song never reached any US chart positions, but was a UK Top 20 hit in 1997.

 A remix of the song was released, featuring a verse from Half-A-Mill and a chorus by Mary J. Blige.

 The word "feds" is censored in the explicit version, in verse 2, performed by Nas, when he says "Never that though Black .4-4's for feds".
</item 11>

<item 12>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 12>

<item 13>
John Alexander (footballer, born 1955)
John Alexander (born 5 October 1955) is an English former footballer who holds the post of club secretary at Manchester United.

 Born in Liverpool, Alexander began his football career with a club called Ulysses, before being picked up by Millwall, for whom he made his league debut in
1976.

 After scoring twice in 15 appearances over the course of two years with Millwall, he moved to Reading; he enjoyed greater success with Reading, scoring nine
goals in 25 games.

 In 1981, he joined Northampton Town, but spent just one season with them before retiring from football at the age of 26 in 1982.

 Upon retiring from football, Alexander got a job with the BBC, but he later returned to football as club secretary at Watford.

 In 2000, he took up the same post at Tottenham Hotspur, spending 10 years there before applying for the same job at Manchester United, where he would replace
the retiring Ken Ramsden.

 He took over at Manchester United on 1 July 2010.

 He is the uncle of Liverpool player Trent Alexander-Arnold.
</item 13>

<item 14>
Rock Star (TV series)
Rock Star is a television series produced by Mark Burnett, David Goffin, and Lisa Hennessy in which aspiring singers from all around the world competed to
become the lead singer of a featured group.

 It debuted on CBS on July 11, 2005, to mediocre ratings.

 The show was hosted by television personality and commercial spokeswoman Brooke Burke and Jane's Addiction & Red Hot Chili Peppers lead guitarist Dave Navarro.

 In Australian band INXS chose J.D. Fortune as their new lead singer.

 For , the band Rock Star Supernova chose Lukas Rossi as the lead singer of their new supergroup.
</item 14>

<item 15>
Afrodiziak
In 1984 and 1985 they performed on Madness's albums "Keep Moving" and "Mad Not Mad" respectively, also appearing in the video for the Madness single "Sweetest
Girl".

 Also in 1985, they performed backing vocals on the first two songs on Howard Jones' second album, "Dream Into Action", both of which ("Things Can Only Get
Better" and "Life in One Day") became worldwide hit singles; later that year, they went on tour as part of Jones' band.

 Other acts the group sang backup for include Japan, Ian Gillan, Aztec Camera, Maxi Priest, Aswad, Sam Brown, and Julia Fordham.

 Besides "The Tube", Afrodiziak also appeared on "Top of the Pops", "The Old Grey Whistle Test", "Solid Gold", and "American Bandstand".

 They performed live at the Montreux Jazz Festival, Live Aid Japan, Red Nose Day of Charity, and the first Free Nelson Mandela Concert.
</item 15>

<item 16>
Elton John
He has also composed music, produced records, and has occasionally acted in films.

 John owned Watford Football Club from 1976 to 1987, and 1997 to 2002.

 He is an honorary Life President of the club, and in 2014 had a stand named after him at the club's home stadium.
</item 16>

<item 17>
Luton Airport (song)
Let's put the record straight on "Luton Airport" it was born out of an advert for Campari featuring Loraine Chase and other 'Celebrity' Actors.

 It was written off the back of the advert cashing in on its success .

 It was produced by Dave Dee at WEA records.

 The lead singer was not Dina Payne but a top TV dancer named Bee Rowley who worked with many of the leading TV choreographers of the 80's including Geoff
Richer, Nigel Lithco and Arlene Phillips- Dina along with two other girls in the group supplied the backing vocals.

 Cats UK with Bee Rowley as lead singer made a follow up cover version of " Sixteen Looking for Love" which failed to reach the charts.

 The group was disbanded.

 Despite their appearances on "T.O.P and making revenue from sales none of the 'Group received a penny for their hard work and time fronting and performing the
record because as often the song writers (NOT Dave Dee - the producer) took their royalties but didn't the artists.
</item 17>

<item 18>
Elton John
Sir Elton Hercules John, (born Reginald Kenneth Dwight; 25 March 1947), is an English singer, pianist, and composer.

 He has worked with lyricist Bernie Taupin as his songwriting partner since 1967; they have collaborated on more than 30 albums to date.

 In his five-decade career Elton John has sold more than 300million records, making him one of the best-selling music artists in the world.

 He has more than fifty Top 40 hits, including seven consecutive No. 1 US albums, 58 "Billboard" Top 40 singles, 27 Top 10, four No. 2 and nine No. 1.

 For 31 consecutive years (1970–2000) he had at least one song in the "Billboard" Hot 100.

 His tribute single, re-penned in dedication to the late Princess Diana, "Candle in the Wind 1997" sold over 33million copies worldwide and is the best-selling
single in the history of the UK and US singles charts.

 He has also composed music, produced records, and has occasionally acted in films.
</item 18>

<item 19>
The Flowers of Romance (band)
The Flowers of Romance were an early punk band, formed in mid-1976 by Jo Faull and Sarah Hall.

 The band never played live or released any recordings, and, like London SS and Masters of the Backside, are more famed for the number of band members that
later became well known, including: Sid Vicious of the Sex Pistols, Keith Levene (an early member of The Clash and later of Public Image Ltd) and Palmolive and
Viv Albertine, who went on to play in The Slits.

 Despite never playing live, they were interviewed by a fanzine named "SKUM", in which Sid Vicious proclaimed "I'll just be the yob that I am now".
</item 19>

<item 20>
A Boy in a Man's World
A Boy in a Man's World is the second studio album by Mucky Pup.

 The album was recorded at Nevessa Productions and released in 1989 through Torrid Records and Roadrunner Records.

 The album features a re-recorded version of "U-Stink-But-I-♥-U," which the band had previously won a Bloom County songwriting contest with.

 The band would also shoot their first music video for this song.

 The album also features "Batman", a song based on an urban legend that also contains a snippet of the title theme to the 1966 "Batman" TV.
</item 20>
=== END ITEM id=3ac174f8f0dd5a29 ===

=== ITEM id=04d9dae8d9a1ba0c ===
Gold sentences and facts:
Sentence 0: The first installment , Divergent ( 2014 ) , grossed over $288 million worldwide , while the second installment , The Divergent Series : Insurgent ( 2015 ) , grossed over $297 million worldwide . Insurgent was also the first Divergent film to be released in IMAX 3D . The third installment , The Divergent Series : Allegiant ( 2016 ) , grossed $179 million . Thus , the first three films of the series have grossed over $765 million worldwide . A fourth film , The Divergent Series : Ascendant was never made , due to Allegiant 's poor showing at the box office .
  Fact 0.0: Divergent (2014) is the first installment of the Divergent series.
  Fact 0.1: Divergent grossed over $288 million worldwide.
  Fact 0.2: The Divergent Series: Insurgent (2015) is the second installment of the Divergent series.
  Fact 0.3: The Divergent Series: Insurgent grossed over $297 million worldwide.
  Fact 0.4: The Divergent Series: Insurgent was the first Divergent film released in IMAX 3D.
  Fact 0.5: The Divergent Series: Allegiant (2016) is the third installment of the Divergent series.
  Fact 0.6: The Divergent Series: Allegiant grossed $179 million.
  Fact 0.7: The first three films of the Divergent series have grossed over $765 million worldwide in total.
  Fact 0.8: The Divergent Series: Ascendant is a fourth film that was never made.
  Fact 0.9: The Divergent Series: Ascendant was never made due to The Divergent Series: Allegiant's poor showing at the box office.

Retrieved items:
<item 1>
The Divergent Series
Retrieved July 20 , 2013 . Jump up ^ Christina Radish ( May 2013 ) . `` Author Veronica Roth Talks DIVERGENT , the Film 's Casting , How Neil Burger 's Vision
Compares to Her Own , the Final Book ALLEGIANT , and More '' . Archived from the original on 2013 - 06 - 19 . Retrieved June 6 , 2013 . Jump up ^ Vlessing ,
Etan ( March 13 , 2013 ) . `` Analysts Boost Lionsgate Price Target on ' Ender 's Game ' , ' Divergent ' Prospects '' . reelchicago.com . Retrieved June 8 ,
2013 . ^ Jump up to : Trumbore , Dave ( December 16 , 2013 ) . `` Summit Sets Release Dates for DIVERGENT Threequel ALLEGIANT , Plus GODS OF EGYPT and STEP UP
ALL IN '' . Collider.com . Retrieved December 17 , 2013 . Jump up ^ Trumbore , Dave ( May 7 , 2013 ) .
</item 1>

<item 2>
The Divergent Series
Cancelled film ( edit ) A Third sequel to the film was initially planned , with a March 2017 release , based on the latter half of the Allegiant book . The
timing was changed to a June 2017 release , with Lee Toland Krieger then attached as the movie 's director . Ascendant ( TV Series ) ( edit ) In July 2016 ,
after the poor performance of the third film at the box office , the producers considered creating the fourth as a television film , which would add new
characters to the story who could continue in a spinoff television series , moving beyond the books . In September 2016 , Shailene Woodley stated on Today that
the film versus television decision was not finalized , and that it was `` a limbo waiting game '' . In the same interview Woodley spoke despairingly of the
chances of her returning to the project in a television format , although noting she would be open to returning to it as a theatrical film . In February 2017 ,
with the producers having confirmed that it would be a television project , it was announced that Woodley had backed out of her starring role .
</item 2>

<item 3>
The Divergent Series
Variety . Jump up ^ `` Divergent ( 2014 ) '' . Box Office Mojo . IMDB . March 21 , 2014 . Retrieved October 2 , 2014 . ^ Jump up to : `` The Divergent Series :
Insurgent ( 2015 ) '' . Box Office Mojo . Retrieved March 22 , 2015 . Jump up ^ `` ' The Divergent Series : Insurgent ' to Open in 3D ; See the New Motion
Posters '' . Retrieved October 28 , 2014 . Jump up ^ White , James ( August 23 , 2012 ) . `` Neil Burger Wants To Be Divergent '' . Empire . Retrieved May 24 ,
2013 . Jump up ^ `` ' Divergent ' Movie Scoop : Screenwriter Evan Daugherty Spills on the Adaptation '' . Retrieved June 8 , 2013 . Jump up ^ `` ' Game of
Thrones ' writer Vanessa Taylor joins ' Divergent ' to co-write script '' . Retrieved July 20 , 2013 .
</item 3>

<item 4>
The Divergent Series
In August 2017 , Starz and Lionsgate Television announced that they were beginning to develop the TV series . Recurring cast and characters ( edit ) See also :
List of Divergent characters Character Films Divergent ( 2014 ) The Divergent Series : Insurgent ( 2015 ) The Divergent Series : Allegiant ( 2016 ) The
Divergent Series : Ascendant ( TBA ) Beatrice `` Tris '' Prior Shailene Woodley TBA Tobias `` Four '' Eaton Theo James TBA Christina Zoë Kravitz TBA Peter Hayes
Miles Teller TBA Caleb Prior Ansel Elgort TBA Marcus Eaton Ray Stevenson Tori Wu Maggie Q Jeanine Matthews Kate Winslet Natalie Prior Ashley Judd Eric Coulter
Jai Courtney Max Mekhi Phifer Will Ben Lloyd - Hughes Andrew Prior Tony Goldwyn Lauren Justine Wachsberger Evelyn Johnson - Eaton Naomi Watts TBA Johanna Reyes
Octavia Spencer Uriah Pedrad Keiynan Lonsdale Edgar Jonny Weston David Jeff Daniels TBA Matthew Bill Skarsgård TBA Al Christian Madsen Molly Amy Newbold Edward
Ben Lamb Jack Kang Daniel Dae Kim Marlene Suki
</item 4>

<item 5>
The Divergent Series
by Veronica Roth Composer Junkie XL Joseph Trapanese N / A Cinematographer Alwin H. Küchler Florian Ballhaus Editor ( s ) Richard Francis - Bruce Nancy
Richardson Nancy Richardson Stuart Levy Stuart Levy N / A Production companies Red Wagon Entertainment Summit Entertainment Red Wagon Entertainment Summit
Entertainment Mandeville Films Red Wagon Entertainment Mandeville Films N / A Distributor Lionsgate Summit Entertainment N / A Running time 139 minutes 119
minutes 121 minutes TBA Release date March 21 , 2014 March 20 , 2015 March 18 , 2016 TBA Reception ( edit ) Further information on the reception of each film :
Divergent ( film ) § Reception , The Divergent Series : Insurgent § Reception , and The Divergent Series : Allegiant § Reception Though the first two films were
commercially successful , the series as a whole has not been well received by critics . Each successive film release has been rated lower than the previous
release on review aggregator websites . Negative reviews of the third novel Allegiant and the studios ' decision to split it into two films have been blamed for
the third film 's lackluster performance at the box office .
</item 5>

<item 6>
The Divergent Series
The first installment , Divergent ( 2014 ) , grossed over $288 million worldwide , while the second installment , The Divergent Series : Insurgent ( 2015 ) ,
grossed over $297 million worldwide . Insurgent was also the first Divergent film to be released in IMAX 3D . The third installment , The Divergent Series :
Allegiant ( 2016 ) , grossed $179 million . Thus , the first three films of the series have grossed over $765 million worldwide . A fourth film , The Divergent
Series : Ascendant was never made , due to Allegiant 's poor showing at the box office .
</item 6>

<item 7>
The Divergent Series
The Divergent Series : Allegiant ( 2016 ) ( edit ) Main article : The Divergent Series : Allegiant On December 16 , 2013 , Summit Entertainment announced that
the film adaptation of Allegiant would be released on March 18 , 2016 . On April 11 , 2014 , Lionsgate announced that the film adaptation would be split into
two films with the first part titled , The Divergent Series : Allegiant -- Part 1 . The film was then re-titled as The Divergent Series : Allegiant . Tris must
escape with Four and go beyond the wall enclosing Chicago . For the first time ever , they will leave the only city and family they have ever known in order to
find a peaceful solution for their embroiled city . Once outside , old discoveries are quickly rendered meaningless with the revelation of shocking new truths .
Tris must quickly decide who she can trust as a ruthless battle ignites beyond the walls of Chicago . In order to survive , Tris will be forced to make
impossible choices about courage , allegiance , sacrifice and love .
</item 7>

<item 8>
The Divergent Series
. Deadline.com . Retrieved March 19 , 2016 . External links ( edit ) Official website Divergent on IMDb Divergent at AllMovie Divergent at Box Office Mojo
Divergent at Metacritic Divergent at Rotten Tomatoes ( hide ) Divergent series by Veronica Roth Book series Divergent Insurgent Allegiant Film series Divergent
The Divergent Series : Insurgent The Divergent Series : Allegiant Music Divergent : Original Motion Picture Soundtrack The Divergent Series : Insurgent --
Original Motion Picture Soundtrack Spin - offs Four : A Divergent Collection `` Free Four '' The World of Divergent : The Path to Allegiant Other Characters
Factions Retrieved from `` https://en.wikipedia.org/w/index.
</item 8>

<item 9>
The Divergent Series
They have been produced by Lucy Fisher , Pouya Shabazian , and Douglas Wick . The series star Shailene Woodley and Theo James as lead characters Beatrice Prior
( Tris ) and Tobias Eaton ( Four ) , respectively . The supporting cast includes Ansel Elgort , Zoë Kravitz , and Miles Teller . Kate Winslet played the main
antagonist in the first two films . The first film in the series was directed by Neil Burger , while the second and third films were directed by Robert
Schwentke . The Veronica Roth novels consist primarily of the trilogy ( ' Divergent ' , ' Insurgent ' , ' Allegiant ' ) . Development began in 2011 following
Summit 's acquisition of the film rights to the Divergent novel in partnership with production company Red Wagon Entertainment . The studios announced
production on the sequel following the first film 's strong performance in Thursday late - night screenings , where it grossed $4.9 million . They acquired film
rights to the Allegiant novel in December 2013 , deciding in April 2014 to split the third novel into a two - part film adaptation .
</item 9>

<item 10>
The Divergent Series
Variety . Jump up ^ `` ' Divergent ' Threequel ' Allegiant ' Taps ' Maze Runner ' Writer ( Exclusive ) '' . Jump up ^ `` ' Insurgent ' Director Robert Schwentke
Returning for ' Allegiant Part 1 ′ ( EXCLUSIVE ) '' . Variety . ^ Jump up to : Mia Galuppo ( September 10 , 2015 ) . `` Final Two ' Divergent ' Films Get New
Titles , Logos '' . The Hollywood Reporter . ( Prometheus Global Media ) . Retrieved September 11 , 2015 . Jump up ^ `` Shailene Woodley Talks ' Divergent '
Movie Casting '' . Retrieved June 8 , 2013 . Jump up ^ `` Who Has ' Divergent ' Chemistry With Shailene Woodley ? '' . Retrieved June 8 , 2013 . Jump up ^ Kit ,
Borys . `` Jack Reynor Lands Starring Role in ' Transformers 4 ' '' . The Hollywood Reporter . Retrieved June 8 , 2013 .
</item 10>

<item 11>
The Divergent Series
Variety . July 20 , 2016 . Retrieved July 21 , 2016 . Jump up ^ `` The Divergent Series : Ascendant Movie ( Pre-Production ) : Dec. 29 , 2016 - added Lionsgate
as a distributor '' . Movie Insider . Jump up ^ `` Lionsgate Offers Confident Outlook for ' Divergent ' TV Spinoff : ' There 's a Tremendous Fandom ' '' .
variety . August 4 , 2016 . Retrieved 26 August 2016 . ^ Jump up to : `` Shailene Woodley on Divergent Finale Ascendant : We 're in `` Limbo '' `` . September
12 , 2016 . Retrieved February 1 , 2017 . Jump up ^ `` Shailene Woodley Has Officially Exited The ' Divergent ' Franchise '' . Uproxx . February 8 , 2017 .
Retrieved February 8 , 2017 . Jump up ^ Andreeva , Nellie ( 2 August 2017 ) .
</item 11>

<item 12>
The Divergent Series
Neil Burger was announced as the director on August 23 , 2012 . Evan Daugherty , who co-wrote the screenplay with Vanessa Taylor , said , `` I get hung up on
the toughness of the movie but of equal importance is the love story between Tris and Four . It 's inherently and inextricably linked to Tris ' character
journey . There will be plenty of sexual tension and chemistry , but it 's important that all of that stuff does n't just feel like it 's thrown in , but that
it all helps Tris grow as a character . '' Daugherty further added , `` It 's tricky because the book is a very packed read with a lot of big ideas . So ,
distilling that into a cool , faithful two - hour movie is challenging . Not only do you have to establish five factions , but you have to acknowledge that
there 's a sixth entity , which is the divergent , and you also have the factionless . So there 's a world that really has to be built out for the big screen
... the movie is going to do it a little more efficiently . ''
</item 12>

<item 13>
The Divergent Series
311,018 $418,097,997 $765,409,015 Critical and public response ( edit ) Film Rotten Tomatoes Metacritic CinemaScore Divergent 41 % ( 203 reviews ) 48 ( 38
reviews ) The Divergent Series : Insurgent 28 % ( 184 reviews ) 42 ( 40 reviews ) A - The Divergent Series : Allegiant 12 % ( 171 reviews ) 33 ( 33 reviews )
See also ( edit ) 2010s portal Film in the United States portal Science fiction portal References ( edit ) ^ Jump up to : `` Summit Entertainment 's Post - '
Twilight ' Plans Are ' Divergent ' '' . Retrieved June 6 , 2013 . Jump up ^ `` ' Divergent ' Debuts to $4.9 Million , Lionsgate Greenlights ' Insurgent ' '' .
Retrieved May 27 , 2014 . Jump up ^ `` Lionsgate Splitting Third ' Divergent ' Book ' Allegiant ' into Two Films , Allegiant ( 2016 ) and Ascendant ( 2017 ) ''
. Variety .
</item 13>

<item 14>
The Divergent Series
For the mathematical use , see Divergent series . The Divergent Series Produced by Lucy Fisher Douglas Wick Pouya Shabazian Based on The Divergent trilogy by
Veronica Roth Starring Shailene Woodley Theo James Zoë Kravitz Miles Teller Ansel Elgort Production company Red Wagon Entertainment Summit Entertainment
Distributed by Summit Entertainment Lionsgate Release date 1 : March 21 , 2014 ( 2014 - 03 - 21 ) 2 : 000000002015 - 03 - 20 - 0000 March 20 , 2015 3 :
000000002016 - 03 - 18 - 0000 March 18 , 2016 4 : Cancelled Running time 379 minutes ( 3 films ) Country United States Language English Budget Total ( 3 films )
: $305 million Box office Total ( 3 films ) : $765,409,015 The Divergent Series is a feature film trilogy based on the Divergent novels by the American author
Veronica Roth . Distributed by Summit Entertainment and Lionsgate Films , the series consists of three science fiction films set in a dystopian society .
</item 14>

<item 15>
The Divergent Series
When she discovers a conspiracy by a faction leader to destroy all Divergents , Tris must learn to trust in the mysterious Four and together they must find out
what makes being Divergent so dangerous before it 's too late . The Divergent Series : Insurgent ( 2015 ) ( edit ) Main article : The Divergent Series :
Insurgent As they search for allies and answers in the wake of the uprising , Tris and Four are on the run . Hunted by Jeanine Matthews , leader of the Erudite
faction , Tris and Four race against time as they try to figure out what Abnegation sacrificed their lives to protect , and why the Erudite leaders will do
anything to stop them . Haunted by her past choices but desperate to protect the ones she loves , Tris faces one impossible challenge after another as she
unlocks the truth about the past and ultimately the future of her world .
</item 15>

<item 16>
The Divergent Series
Veronica Roth and Neil Burger have acted as executive producers on the first two films . Summit Entertainment and Lionsgate collaborated on all four films . On
April 11 , 2014 , the studio decided to split the final book , Allegiant , into two parts , much like Harry Potter and the Deathly Hallows -- Parts 1 and 2 ,
The Twilight Saga : Breaking Dawn -- Parts 1 and 2 , and The Hunger Games : Mockingjay -- Parts 1 and 2 . Directors ( edit ) Neil Burger directed the first film
, Divergent , and was originally going to direct the sequel , The Divergent Series : Insurgent , but in December 2013 it was announced that Burger would not
return , due to him still working on post-production work for the first film . Speaking on the subject the director stated , `` There was no breathing room .
They were like , ' We 're holding to a March 2015 release date , and we have to start no later than May 2014 . ' It was a recipe for failure , at least with me
on board . I would n't be able to do either thing right .
</item 16>

<item 17>
The Divergent Series
On December 16 , 2013 , it was announced that Neil Burger , director of Divergent , would not return to direct Insurgent as he was still working on the first
film . On February 13 , 2014 , it was announced that Robert Schwentke was offered the director position for the film and that Akiva Goldsman had been hired to
re-write Duffield 's script . Also in December 2013 , Summit Entertainment announced that the film adaptation of Allegiant , the third and final novel in the
Divergent trilogy , would be released in March 2016 , serving as the finale of the series , which at the time was planned as a trilogy , but on April 11 , 2014
, the studio decided to split the novel into a two - part film , much the like the Harry Potter , Twilight , and Hunger Games franchises did with the finales of
their series .
</item 17>

<item 18>
The Divergent Series
Jump up ^ Andreeva , Nellie ( 2 August 2017 ) . `` ' Ascendant ' : TV Series Based On the ' Divergent ' Movie Franchise In Works At Starz From Lionsgate '' .
Deadline . Jump up ^ `` Divergent ( 2014 ) '' . Box Office Mojo . Retrieved July 1 , 2014 . Jump up ^ `` The Divergent Series : Allegiant ( 2016 ) '' . Box
Office Mojo . Retrieved March 25 , 2016 . Jump up ^ `` Divergent at the Box Office '' . Box Office Mojo . Retrieved March 29 , 2015 . Jump up ^ `` Divergent (
2014 ) '' . Rotten Tomatoes . Flixster . Retrieved July 1 , 2016 . Jump up ^ `` Divergent : Reviews ( 2014 ) '' . Metacritic . CBS Interactive . Retrieved 2014
- 03 - 17 .
</item 18>

<item 19>
The Divergent Series
I 'm thrilled ! '' The producers said about his casting : `` We took our time to find the right actor to fill the role of Four , and Theo is definitely the
perfect fit . Veronica has crafted a truly iconic character in Four and we can not wait to begin production and bring him and this story to life for millions of
fans around the world . '' Production ( edit ) Filming for the franchise began on April 16 , 2013 . Film Producers Director Screenwriters Novel by Veronica Roth
Divergent Fisher , Lucy Lucy Fisher Douglas Wick Pouya Shabazian Burger , Neil Neil Burger Evan Daugherty Vanessa Taylor Divergent The Divergent Series :
Insurgent Schwentke , Robert Robert Schwentke Akiva Goldsman Brian Duffield Insurgent The Divergent Series : Allegiant Noah Oppenheim Adam Cooper Bill Collage
Allegiant The Divergent Series : Ascendant Lee Toland Krieger Lucy Fisher , Douglas Wick , and Pouya Shabazian have been producers for all four films in the
series . Veronica Roth and Neil Burger have acted as executive producers on the first two films .
</item 19>

<item 20>
The Divergent Series
Contents ( hide ) 1 Development 1.1 Casting the main roles 2 Production 2.1 Directors 2.2 Scripts 2.3 Cast 2.4 Filming 2.5 Music 3 Plot 3.1 Divergent ( 2014 )
3.2 The Divergent Series : Insurgent ( 2015 ) 3.3 The Divergent Series : Allegiant ( 2016 ) 3.4 Cancelled film 3.5 Ascendant ( TV series ) 4 Recurring cast and
characters 5 Crew 6 Reception 6.1 Box office performance 6.2 Critical and public response 7 See also 8 References 9 External links Development ( edit ) In March
2011 , Summit Entertainment picked up the rights for Divergent with Douglas Wick and Lucy Fisher 's production company Red Wagon Entertainment , while Lionsgate
distributes the franchise . Neil Burger was announced as the director on August 23 , 2012 .
</item 20>
=== END ITEM id=04d9dae8d9a1ba0c ===
