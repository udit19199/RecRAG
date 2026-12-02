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

=== ITEM id=da54369787c67fa0 ===
Gold sentences and facts:
Sentence 0: Spettekaka or spettkaka ("spiddekaga" in native Scanian) is a local dessert of the southern parts of Sweden, chiefly in the province of Scania (Skåne) but also in Halland.
  Fact 0.0: Spettekaka is also called spettkaka.
  Fact 0.1: In native Scanian, spettekaka is called "spiddekaga".
  Fact 0.2: Spettekaka is a local dessert.
  Fact 0.3: Spettekaka is a local dessert of the southern parts of Sweden.
  Fact 0.4: Spettekaka is chiefly found in the province of Scania (Skåne).
  Fact 0.5: Spettekaka is also found in Halland.
Sentence 1: Scanian (   ) is a closely related group of South Swedish dialects spoken in the province of Scania in southern Sweden.
  Fact 1.0: Scanian is a closely related group of South Swedish dialects.
  Fact 1.1: Scanian dialects are spoken in the province of Scania.
  Fact 1.2: Scanian dialects are spoken in southern Sweden.
Sentence 2:  Scanian formed part of the old Scandinavian dialect continuum and are by most historical linguists considered to be an East Danish dialect group, but due to the modern-era influence from Standard Swedish in the region and because traditional dialectology in the Scandinavian countries normally has not considered isoglosses that cut across state borders, the Scanian dialects have normally been treated as a South Swedish dialect group in Swedish dialect research.
  Fact 2.0: Scanian formed part of the old Scandinavian dialect continuum.
  Fact 2.1: Most historical linguists consider Scanian to be an East Danish dialect group.
  Fact 2.2: Standard Swedish has influenced the Scanian dialects in the region in the modern era.
  Fact 2.3: The Scanian dialects have normally been treated as a South Swedish dialect group in Swedish dialect research.
  Fact 2.4: The Scanian dialects have been treated as South Swedish due to the modern-era influence from Standard Swedish in the region.
  Fact 2.5: The Scanian dialects have been treated as South Swedish because traditional dialectology in the Scandinavian countries normally has not considered isoglosses that cut across state borders.

Retrieved items:
<item 1>
The Saga of Gosta Berling
The Saga of Gosta Berling (Swedish: Gösta Berlings saga ) is a 1924 Swedish romantic drama film directed by Mauritz Stiller and released by AB Svensk
Filmindustri, starring Lars Hanson, Gerda Lundequist and Greta Garbo in her native break-out role on film.

 The film is based on the 1891 debut novel of the same name by the Swedish author and Nobel Prize winner Selma Lagerlöf.

 It is also known as Gosta Berling's Saga, The Story of Gosta Berling and The Atonement of Gosta Berling.
</item 1>

<item 2>
Scanian dialect
Scanian (   ) is a closely related group of South Swedish dialects spoken in the province of Scania in southern Sweden.

 Scanian formed part of the old Scandinavian dialect continuum and are by most historical linguists considered to be an East Danish dialect group, but due to
the modern-era influence from Standard Swedish in the region and because traditional dialectology in the Scandinavian countries normally has not considered
isoglosses that cut across state borders, the Scanian dialects have normally been treated as a South Swedish dialect group in Swedish dialect research.

 However, many of the early Scandinavian linguists, including Adolf Noreen and G. Sjöstedt, classified it as "South Scandinavian", and some linguists, such as
Elias Wessén, also considered Old Scanian a separate language, classified apart from both Old Danish and Old Swedish.
</item 2>

<item 3>
South Bergish
South Bergish (German: "Südbergische Dialekte ") or Upper Bergish (German: "Oberbergische Dialekte ") is a group of German dialects of the Bergisches Land
Region East of the Rhine and approximately south of the Wupper and north of the Sieg.

 These dialects are part of the Ripuarian group and thus are also called East Ripuarian.

 Ripuarian dialects are also spoken west of the Rhine up to the German border, and in some small areas next to the respective borders in Belgium and in the
Netherlands.

 Ripuarian Bergish dialects belong to the Middle German group, and thus are varieties of High German, where they belong to the northmost ones.

 In the North, they border to the East Bergish and the West Bergish aka Low Bergish language groups, which are part of the Low Franconian group like Dutch.
</item 3>

<item 4>
Hänt Bild
Hänt Bild is a celebrity magazine published in Sweden.

 The magazine was started in 2003.

 It is part of Aller Media AB.

 It is published on a weekly basis.
</item 4>

<item 5>
Degagna
A Degagna is a public statutory corporation of territorial division in Switzerland.

 It is characteristic of the Leventina valley in the Canton of Ticino.

 It is a smaller division of a "Vicinanza" and is currently treated as the same as a "patriziato" under Swiss law.

 It began as church-territorial unit, was transformed over time due to economic changes.

 The "Degagna" owns common property, such as pastures, meadows and woods.

 Its members have in common certain rights in the territory owned.

 In the past, the "Degagna" was also in charge of maintenance of roads touching the area of common property.

 It was ruled by a consul, who was elected by a meeting of "degagnesi".

 Under the direction of the consul, the representatives of the "Degagna" are sent to the executive group over the "Vicinanza".
</item 5>

<item 6>
Nagoya dialect
The Nagoya dialect (名古屋弁 , Nagoya-ben ) is a Japanese dialect spoken in Nagoya, Aichi Prefecture.

 In a wide sense, Nagoya dialect means the dialect in the western half of the prefecture (formerly part of Owari Province), and in that case, it is also called
Owari dialect (尾張弁 "Owari-ben").

 The dialect spoken in the eastern half of the prefecture (formerly part of Mikawa Province) is different from Nagoya dialect and called Mikawa dialect (三河弁
"Mikawa-ben").
</item 6>

<item 7>
Ebba Witt-Brattström
Ebba Witt-Brattström (born 1953) is a Swedish scholar in comparative literature.

 She is Professor of Literature and head of department at Södertörn University outside Stockholm, and a well-known feminist.

 In the 1970s she was a member of the feminist organisation Grupp 8, and in 2005 she was one of the founders of the feminist political organisation and party
Feministiskt Initiativ, although she later distanced herself from the organisation and criticized its alleged strong left-wing tendencies.
</item 7>

<item 8>
Upper Saxon German
Upper Saxon (German: "Obersächsisch" ) is an East Central German dialect spoken in much of the modern German State of Saxony and in the adjacent parts of
Saxony-Anhalt and Thuringia.

 Though colloquially called "Saxon" ("Sächsisch" ), it is not to be confused with the Low Saxon dialect group in Northern Germany.

 Upper Saxon is closely linked to the Thuringian dialect spoken in the adjacent areas to the west.
</item 8>

<item 9>
Scoliopus
Scoliopus, or fetid adderstongue, is a genus of plant within the Liliaceae family consisting of two species, "Scoliopus bigelovii" and "S. hallii."

 Both are found in deep shaded forests, primarily in the coastal counties of the western United States from central California to northern Oregon.

 The name ""Scoliopus"" derives from the Greek words "skolios" and "pous", meaning curved foot, a reference to the shape of the pedicel.

 Taxonomists believe that "Scoliopus" is closely related to "Calochortus", "Prosartes", "Streptopus" and "Tricyrtis", which all have creeping rhizomes as well
as styles that divide at the tip.
</item 9>

<item 10>
Scandinavian folklore
Scandinavian folklore or Nordic folklore is the folklore of Norway, Sweden, Finland, Denmark, Iceland and the Faroe Islands.
</item 10>

<item 11>
German Spitz (Klein)
The German Spitz Klein is a breed of dog of the German Spitz type.

 They are usually classed as a toy or utility breed.
</item 11>

<item 12>
Irpinian dialect
The Irpinian dialect, or Irpino, is the dialect spoken in almost all of the comuni in the Province of Avellino in the Italian region of Campania.

 It is a variant of the Neapolitan language but does however differ from pure neapolitan in certain phrases, pronunciation and the use of definite articles.

 The dialect however is heavily influenced by its geographical neighbours.

 For example in the northern area of Avellino, there are some undertones of the accent from Benevento.

 The dialect spoken in Ariano Irpino or the other towns close to the border with Apulia also has a distinct pugliese tone.
</item 12>

<item 13>
Ghegs
The Ghegs or Gegs (Albanian: "Gegët" ) are one of two major ethnic subgroups of Albanians (the other being the Tosks) differentiated by their cultural,
linguistic, social and religious characteristics.

 The Ghegs live in Albania (north of the Shkumbin river), Kosovo, Macedonia and Montenegro.

 The name Gheg is derived from the term initially used by Orthodox population of pre-Ottoman Albania for confessional denotation when referring to their
Catholic neighbors who converted to Catholicism to better resist the Orthodox Serbs.

 The Ghegs speak Gheg Albanian, one of the two main dialects of Albanian language.

 The social organization of the Ghegs was traditionally tribal, with several distinct tribal groups of Ghegs.
</item 13>

<item 14>
Hakata dialect
Hakata dialect (博多弁 , Hakata-ben ) is a Japanese dialect spoken in Fukuoka city.

 Hakata dialect originated in Hakata commercial district, while a related Fukuoka dialect (福岡弁 , Fukuoka-ben ) was spoken in the central district.

 Hakata dialect has spread throughout the city and its suburbs.

 Most of Japanese regard Hakata dialect as the dialect typical of Fukuoka, so it is sometimes called "Fukuoka-ben".
</item 14>

<item 15>
Skogsrå
The skogsrå , (Forest Rå), "Skogsfrun" (The Mistress of the Forest), "Skogssnuvan", "Skogsnymfen" (Forest Nymph), "Råndan" (the Rå) or "huldra", was a mythical
creature of the forest, or Rå, in Swedish folklore.
</item 15>

<item 16>
Henrik Dorsin
Per "Henrik" Dorsin (born 20 November 1977) is a Swedish actor, comedian, singer and revue-artist.

 Dorsin started his career as an extra in the 1995 film Vinterviken.

 He started his television career in the satire-show Detta har hänt in 1998.

 He then worked as a revue-artist and dramatist, he produced the revue Slängar av sleven, and has participated in shows with the theater group Stockholms
blodbad.

 He also worked with the SVT entertainment show Säpop, and he has been part of the TV4 comedy show "Parlamentet".

 In 2007 he won the Karamelodiktstipendiet by Povel Ramel.

 In 2014 Dorsin toured with the comedy play "Henrik Dorsin - näktergalen från Holavedsvägen".

 And since 2014 Dorsin runs the theater Scalateatern in Stockholm.
</item 16>

<item 17>
Hänt Extra
Hänt Extra is a Swedish language weekly celebrity and youth magazine published by Aller Media in Stockholm, Sweden.
</item 17>

<item 18>
German Spitz
German Spitz is used to refer to both a breed of dog and category or type of dog.

 Several modern breeds have been developed from the German Spitz, and are either registered as separate breeds or as varieties of German Spitz.

 All the "German Spitz type" dogs are dogs of the Spitz type of German origin.

 The Großspitz, Mittelspitz, and Kleinspitz breeds of "German Spitz type" are also called the German Spitz in English.
</item 18>

<item 19>
Spettekaka
Spettekaka or spettkaka ("spiddekaga" in native Scanian) is a local dessert of the southern parts of Sweden, chiefly in the province of Scania (Skåne) but also
in Halland.

 It is an important part of the Scanian culinary heritage.

 The name means "cake on a spit", and this describes the method of preparation: it is the Swedish variation on the spit cake.
</item 19>

<item 20>
Mikawa dialect
The Mikawa dialect (三河弁 , Mikawa-ben ) is a Japanese dialect spoken in eastern half of Aichi Prefecture, former Mikawa Province.

 It is subdivided into western variety centered Okazaki and eastern variety centered Toyohashi.

 The Mikawa dialect is classified into the Gifu-Aichi group of the Tokai-Tosan dialect with the Nagoya dialect spoken in western half of Aichi Prefecture,
however the Mikawa dialect also closes to dialects spoken in western Shizuoka Prefecture and southern Nagano Prefecture.
</item 20>
=== END ITEM id=da54369787c67fa0 ===

=== ITEM id=4b5a4bb8b901f0c5 ===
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
NBC Sunday Night Football introduced permanent score displays in 2006, replacing periodic score updates and establishing graphics later adopted across NBC
Sports, with variations by sport. The 2009 redesign added team-colored down-and-distance details and animated touchdown announcements; 2010 brought timeout
indicators and other adjustments. A unified 2012 package improved readability and used team colors. In 2014, NBC added a virtual line of scrimmage and moved the
play clock, then adopted 16:9 letterboxing. A new
</item 1>

<item 2>
NFL individual records listed: Most pick-sixes in a quarter is 3, shared by Ed Baker (Dec. 17, 1972) and Paul Christman (Nov. 5, 1950); in a game, 3, achieved
multiple times, most recently by Eli Manning (Nov. 25, 2007); in a season, 6, by Peyton Manning (2001) and Rudy Bukich (1966); and in a career, 31,
</item 2>

<item 3>
NBC Sunday Night Football
Then the banner returns to normal and show the change in the team 's score . Additionally ( beginning with Week 9 ) , timeout indicators were added below each
team 's respective scores . For the 2010 season , the timeout indicators were changed to three white trapezoids below the team abbreviations , and the play
clock was moved from above the team in possession of the football to above the game clock ( for the final two minutes of regulation and if necessary , overtime
) . The down markers also changed in 2010 , which is now featuring the team logo next to the down marker . 2012 -- 14 ( edit ) The scoring banner used from 2012
to 2014 , starting with the 2011 NFL Wild Card playoffs to Week 17 of the 2014 NFL regular season . Notice the addition of timeout indicators at the bottom ,
and the cleaner and larger looking font in the team 's initials .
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
Defensive three-second violation
corners Motion Princeton Run and gun Grinnell System Nellie Ball Small ball Triangle Defense 1 - 2 - 1 - 1 1 -- 3 -- 1 2 -- 3 zone Amoeba Box - and - one Double
team Full - court press Hack - a-Shaq Jordan Rules Line Man - to - man Match - up zone Triangle - and - two Zone Equipment Backboard Ball Breakaway rim Court
Half court Key Net Possession arrow Whistle Clothing Basketball sleeve Finger sleeve Air Jordan Chuck Taylor All - Stars Miscellaneous 100 - point scorers 50 --
40 -- 90 club AAU All - Americans AAU champions Mikan Drill Player tracking Shootaround Tip drill Winning streaks This basketball - related article is a stub .
You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Defensive_three-second_violation&oldid=803130800 ''
Categories : Basketball penalties Basketball stubs Hidden categories : Wikipedia articles needing clarification from November 2015 All stub articles Talk About
Wikipedia Français Edit links This page was last edited on 30 September 2017 , at 17 : 04 . About Wikipedia
</item 5>

<item 6>
After a scuffle with former Falcons teammate Andre Rison, Deion Sanders intercepted Jeff George and returned it 93 yards, taunting Atlanta’s sideline before
high-stepping into the end zone. He was named 1994 NFL Defensive Player of the Year and intercepted a pass in the 49ers’ 49–26 Super Bowl XXIX win, earning his
first championship ring. After the season, Sanders and agent Eugene Parker pursued offers from several teams, including Dallas, which needed a cornerback after
</item 6>

<item 7>
Defensive three-second violation
`` PBA get fresh look this season '' . Arab News . Retrieved January 13 , 2014 . Jump up ^ `` WNBA Announces Rules Changes for 2013 Season '' . WNBA . Retrieved
Dec 16 , 2012 . Basketball ( outline ) General topics History of basketball James Naismith Variations of basketball Leagues Statistics Glossary of terms Index
of articles Rules Bonus Jump ball Officials Turnover Violation 3 seconds Offense Defense 5 seconds Basket interference Carrying Double dribble Goaltending Shot
clock Traveling Foul Flagrant Personal Technical Game play Air ball Alley - oop Assist Backboard shattering Ball hog Block Buzzer beater Cherry picking Dribble
Crossover Dunk Euro step Fadeaway Fast break Fly Flop Jump shot Layup Finger roll Field goal Four - point play Free throw Hook shot Moves Pick and roll
Positions Posterized Playbook Rebound Point Screen Back screen Slashing Steal Three - pointer Three - point play Uncontested shot Strategy General Sixth man
Offense Continuity offense Flex Shuffle UCLA High Post Wheel Dribble drive motion Four corners Motion Princeton Run and gun Grinnell System Nellie Ball Small
ball Triangle Defense 1
</item 7>

<item 8>
Defensive three-second violation
The WNBA started using it in 2013 . References ( edit ) Jump up ^ NBA Official Rules ( 2009 - 2010 ) Rule 10 , Section VII , B. Retrieved July 25 , 2010 Jump up
^ NBA Official Rules ( 2009 - 2010 ) Rule 10 , Section VII , D. Retrieved July 25 , 2010 Jump up ^ NBA Official Rules ( 2009 - 2010 ) Rule 10 , Section VII , E.
Retrieved July 25 , 2010 Jump up ^ NBA Official Rules ( 2009 - 2010 ) Rule 10 , Section VII , Penalty . Retrieved July 25 , 2010 Jump up ^ Blinebury , Fran (
June 8 , 2006 ) . `` Rule changes have NBA back in the fast lane '' . Houston Chronicle . Retrieved July 26 , 2010 . Jump up ^
http://www.sportingcharts.com/dictionary/nba/defensive-three-second-violation.aspx Jump up ^ Cruz , Agnes ( January 24 , 2003 ) . `` PBA get fresh look this
season '' . Arab News .
</item 8>

<item 9>
2017–18 NBA season
NBA.com . Turner Sports Interactive , Inc . February 13 , 2016 . Retrieved June 21 , 2017 . Jump up ^ `` A first look at the NBA 's refreshed logo '' . NBA.com.
6 July 2017 . Retrieved 12 July 2017 . Jump up ^ Feldman , Dan . `` NBA moves up trade deadline , reduces timeouts '' . sports.yahoo.com . Yahoo ! Sports .
Retrieved 12 July 2017 . Jump up ^ Ward - Henninger , Colin . `` NBA moves trade deadline to before All - Star Game , reduces amount of timeouts '' .
CBSSports.com . CBS Sports . Retrieved 12 July 2017 . Jump up ^ Brown , Maury . `` NBA Makes Sweeping Pace - Of - Play Changes ; MLB Likely Next '' . Forbes.com
. Forbes . Retrieved 12 July 2017 . Jump up ^ Dauster , Rob ( April 27 , 2017 ) . `` D - League salaries , two - way contracts increase NBA Draft early entries
'' .
</item 9>

<item 10>
Defensive three-second violation
The offense receives one free throw and retains possession of the ball . Prior to the 2001 -- 2002 NBA season , any form of zone defense was considered an
illegal defense violation and resulted in a warning on the first violation and then a technical foul for any subsequent violations . However , the defensive
three - second violation makes it difficult for NBA defenses to play zone , since zone defenses usually position a player in the middle of the key to stop
penetration . The Philippine Basketball Association used to follow the illegal defense rule until the 2003 PBA season when it was abolished . The high school
game does not use this rule , nor does European basketball . The WNBA started using it in 2013 .
</item 10>

<item 11>
A defensive three-second violation occurs in the NBA when a defender stays in the free-throw lane for over three seconds without actively guarding an opponent
(generally within arm’s length and in a guarding position). The count pauses during a shot, loss of team control, active guarding, when the defender leaves the
lane, or when the defender is about to become legal. A violation is a team technical: the offense gets one free throw and keeps possession. Introduced in
2001–02, the rule
</item 11>

<item 12>
Defensive three-second violation
Defensive three - second violation - Wikipedia Defensive three - second violation Jump to : navigation , search A defensive three - second violation , also
known as illegal defense , is a basketball rules infraction in the National Basketball Association ( NBA ) introduced in the 2001 -- 2002 season . It is
assessed when a member of the defending team spends more than three seconds in the free throw lane ( also known as the 16 - foot lane , or colloquially as `` in
the paint '' ) while not actively guarding an opponent . To be considered actively guarding , a defender must be within arm 's length of an opponent and in a
guarding position . A three - second count is suspended if : a player is in the act of shooting there is a loss of team control the defender is actively
guarding an opponent the defender clears the painted area it is imminent the defender will become legal In addition , a player guarding an opponent with the
ball may be in the paint without actively guarding the opponent . The team committing a defensive three - second violation is assessed a team technical foul .
The offense receives one free throw and retains possession of the ball .
</item 12>

<item 13>
NBC Sunday Night Football
Additionally , the play clock appeared directly above the game clock throughout the entire game . Beginning with the 2014 Hall of Fame Game on August 3 , 2014 ,
the play clock was moved to the right side , next to the down / yardage graphic , of the bottom - screen score banner , which itself remained in the 4 : 3 safe
area . In addition , beginning with the NFL Kickoff Special on September 4 , 2014 , an electronic green - colored line - of - scrimmage marker was added to the
virtual on - field graphic . NBC 's Sunday Night Football was also the last of the five NFL broadcast partners to switch to a full 16 : 9 letterbox presentation
on its 4 : 3 standard - definition feed , a downscaled version of the HD feed 's native 16 : 9 format ( utilizing the Active Format Description # 10 flag ) ,
following Fox ( 2010 ) , ESPN 's Monday Night Football ( 2011 ) , NFL Network 's Thursday Night Football ( 2012 ) and CBS ( 2013 ) . Some of the graphics were
also re-positioned .
</item 13>

<item 14>
2017–18 NBA season
The regular season started eight days earlier than the previous season . This move by the NBA aims for fewer `` back - to - back '' games , even fewer than the
previous season which had already reached an all - time low to help address teams that are `` resting '' their superstars . The NBA decreased the maximum number
of timeouts in a regulation game from 18 to 14 . The three team timeouts during the last two minutes of the game were also decreased to two per team in the last
three minutes to improve the flow and pace of the game . The trade deadline was moved from four days after the NBA All - Star Game to ten days before it , so
teams can settle their rosters before the All - Star break . Free - throw shooters will be assessed a delay - of - game violation if they venture outside of the
three - point line in between attempts . The NBA also added two - way contracted players , signifying an increasing partnership between the NBA and the newly
branded NBA G League . Referees can now assess dangerous closeouts of defenders to jump shooters with little space to land for a technical or a flagrant foul .
</item 14>

<item 15>
2017–18 NBA season
`` D - League salaries , two - way contracts increase NBA Draft early entries '' . CollegeBasketballTalk . Retrieved September 20 , 2017 . Jump up ^ Mahoney ,
Brian . `` NBA referees can rule closeouts as flagrants or technical fouls '' . NBA.com . Retrieved September 22 , 2017 . Jump up ^ Bushnell , Henry . `` The
NBA is cracking down on dangerous Zaza-esque closeouts '' . sports.yahoo.com . Retrieved September 22 , 2017 . Jump up ^ Boone , Kyle ( September 22 , 2017 ) .
`` The NBA is finally cracking down on James Harden 's foul - drawing antics '' . CBSSports.com . Retrieved October 4 , 2017 . Jump up ^ `` NBA implementing '
Zaza Pachulia , ' ' James Harden ' rules '' . NBCSports.com . September 21 , 2017 . Retrieved October 4 , 2017 . Jump up ^ `` NBA Board Of Governors Approves
Changes To Draft Lottery System '' . NBA.com .
</item 15>

<item 16>
Monday Night Football
A permanent score bug would not be introduced until 1997 . 1997 -- 2005 ( edit ) Monday Night Football began using a score bug in 1997 , the second network to
do so after Fox introduced the first regular on - screen scoring bug when it began airing NFL games in 1994 . Prior to this , the graphics package was limited ,
but followed a basic `` ketchup and mustard '' color scheme of red and yellow . The first scorebug included team names , scores , time remaining , and displayed
which quarter the game was in . This design was used through the 1998 season . ABC hosted Super Bowl XXXIV for 1999 , and updated its graphics package to more
closely resemble those of sister cable network ESPN . ABC began using extended abbreviations for team names ( for example , `` TENN '' , `` VIKES '' , `` PACK
'' , and `` FINS '' instead of `` TEN '' , `` MIN '' , `` GB '' , and `` MIA '' ) , as four - letter and five - letter abbreviations were used on ESPN coverage
. The result was a larger scorebug with a more conventional font .
</item 16>

<item 17>
The 2017–18 NBA season began eight days earlier to reduce back-to-back games and discourage resting stars. Rule changes cut timeouts from 18 to 14, moved the
trade deadline to before the All-Star break, penalized free-throw shooters who crossed the three-point line between attempts, and introduced two-way contracts.
Officials gained authority to penalize dangerous landing-space closeouts (“Zaza rule”) and foul-drawing tactics such as lunging into defenders or locking arms
(“Harden rule
</item 17>

<item 18>
Monday Night Football
For NFL telecasts in 2006 and 2007 , a dark gray , metallic scorebug was used , located in an unorthodox placement at the center of the bottom of the screen .
For the 2008 season , a new graphics scheme was introduced that was built around a new display known as the `` dashboard '' ; the scoreboard , which now took
the form of a horizontal bar , was mounted in a dedicated area spanning across the bottom the screen . All lower - third graphics were also displayed within the
dashboard , replacing the scorebar when in use . For the 2009 and 2010 seasons , a revamped version of the 2008 design was used , incorporating a new , metallic
silver design . Timeout indicators were added to the score bar in Week 4 of the 2009 season . For the 2009 season only , a `` 40th anniversary '' logo was
incorporated into the bar in celebration of Monday Night Football 's 40th season . The `` silver '' graphics scheme would later be adopted by other ESPN
properties , such as its college football games in December 2009 .
</item 18>

<item 19>
2017–18 NBA season
Informally dubbed as the `` Zaza Pachulia rule '' . Also , officials can now assess if a player is in a shooting motion when determining if a perimeter foul is
a shooting or a common foul . The type of foul will be determined on the sequencing of the player 's movement if the foul happens before or after the player
starts a shooting motion . Additionally , they can also assess an offensive foul if an offensive player intentionally lunges into the defender or locks arms to
create contact , a rule informally dubbed as the `` Harden rule '' . On September 28 , 2017 , the NBA board of governors approved the changes to the draft
lottery system to discourage teams from losing on purpose . Starting with the 2018 -- 19 NBA season , the teams with the three worst records will have equal
odds at the # 1 pick . In addition , the revised draft lottery will consist of selecting the top four teams instead of the usual three that occurred for over
two decades . The approval for the change was nearly unanimous , with only the Oklahoma City Thunder voting against the change and the Dallas Mavericks
abstaining from voting .
</item 19>

<item 20>
American League
Most umpires made the switch to the inside protector , led by Don Denkinger in 1975 and Jim Evans the next year , although several did not , including Bill
Haller , Lou DiMuro , George Maloney , and Jerry Neudecker , who became the last MLB umpire to use the outside protector in 1985 . In 1994 , the league , along
with the National League , reorganized again , into three divisions ( East , West , and Central ) and added a third round to the playoffs in the form of the
American League Division Series , with the best second - place team advancing to the playoffs as a wild - card team , in addition to the three divisional
champions . In 1998 , the newly franchised Tampa Bay Devil Rays joined the league , and the Arizona Diamondbacks joined the National League : i.e. , each league
each added a fifteenth team . An odd number of teams per league meant that at least one team in each league would have to be idle on any given day , or
alternatively that odd team out would have had to play an interleague game against its counterpart in the other league .
</item 20>
=== END ITEM id=4b5a4bb8b901f0c5 ===

=== ITEM id=7675f97533b89f9a ===
Gold sentences and facts:
Sentence 0: Dual - Parent Family - USDA Average Spending per Child ( not the basic cost of raising ) Age of Child Housing Food Transport . Clothing Health Child Care / Education Misc . Total Before - tax income : Less than $59,410 ( Average = $38,000 ) 0 to 2 2,990 1,160 1,170 640 630 2,040 420 9,050 3 to 5 2,990 1,260 1,230 500 590 1,910 620 9,100 6 to 8 2,990 1,710 1,350 570 660 1,290 630 8,760 9 to 11 2,990 1,970 1,350 580 710 1,910 630 9,520 12 to 14 2,990 2,130 1,480 690 1,090 1,110 700 9,960 15 to 17 2,990 2,120 1,630 730 1,010 1,290 580 9,970 Total 53,820 31,050 24,630 11,130 14,070 23,640 10,740 169,080 Before - tax income : $59,410 to $102,870 ( Average = $79,940 ) 0 to 2 3,920 1,405 1,690 760 850 2,860 890 12,370 3 to 5 3,920 1,490 1,740 610 800 2,740 1,090 12,390 6 to 8 3,920 2,100 1,860 680 940 1,680 1,110 12,290 9 to 11 3,920 2,400 1,870 710 1,000 2,110 1,100 13,110 12 to 14 3,920 2,580 1,990 840 1,410 1,910 1,170 13,820 15 to 17 3,920 2,570 2,150 900 1,330 2,400 1,050 14,320 Total 70,560 37,620 33,900 13,500 18,990 41,100 19,230 234,900 Before - tax income : More than $102,870 ( Average = $180,040 ) 0 to 2 7,100 1,900 2,550 1,050 980 5,090 1,790 20,460 3 to 5 7,100 2,000 2,610 880 930 4,970 1,990 20,480 6 to 8 7,100 2,630 2,730 970 1,080 3,910 2,000 20,420 9 to 11 7,100 2,980 2,730 1,010 1,150 4,350 2,000 21,320 12 to 14 7,100 3,190 2,860 1,170 1,610 4,700 2,070 22,700 15 to 17 7,100 3,180 3,020 1,280 1,520 6,460 1,950 24,510 Total 127,800 47,640 49,500 19,080 21,810 88,440 35,400 389,670
  Fact 0.0: The table gives USDA average spending per child for dual-parent families, not the basic cost of raising a child
  Fact 0.1: Spending categories are housing, food, transport, clothing, health, child care and education, miscellaneous, and total
  Fact 0.2: Dual-parent families with before-tax income under $59,410 have an average before-tax income of $38,000
  Fact 0.3: Dual-parent families with before-tax income under $59,410 and a child aged 0 to 2 spend $2,990 on housing, $1,160 on food, $1,170 on transport, $640 on clothing, $630 on health, $2,040 on child care and education, $420 on miscellaneous, totaling $9,050
  Fact 0.4: Dual-parent families with before-tax income under $59,410 and a child aged 3 to 5 spend $2,990 on housing, $1,260 on food, $1,230 on transport, $500 on clothing, $590 on health, $1,910 on child care and education, $620 on miscellaneous, totaling $9,100
  Fact 0.5: Dual-parent families with before-tax income under $59,410 and a child aged 6 to 8 spend $2,990 on housing, $1,710 on food, $1,350 on transport, $570 on clothing, $660 on health, $1,290 on child care and education, $630 on miscellaneous, totaling $8,760
  Fact 0.6: Dual-parent families with before-tax income under $59,410 and a child aged 9 to 11 spend $2,990 on housing, $1,970 on food, $1,350 on transport, $580 on clothing, $710 on health, $1,910 on child care and education, $630 on miscellaneous, totaling $9,520
  Fact 0.7: Dual-parent families with before-tax income under $59,410 and a child aged 12 to 14 spend $2,990 on housing, $2,130 on food, $1,480 on transport, $690 on clothing, $1,090 on health, $1,110 on child care and education, $700 on miscellaneous, totaling $9,960
  Fact 0.8: Dual-parent families with before-tax income under $59,410 and a child aged 15 to 17 spend $2,990 on housing, $2,120 on food, $1,630 on transport, $730 on clothing, $1,010 on health, $1,290 on child care and education, $580 on miscellaneous, totaling $9,970
  Fact 0.9: Dual-parent families with before-tax income under $59,410 have totals across all age groups of $53,820 housing, $31,050 food, $24,630 transport, $11,130 clothing, $14,070 health, $23,640 child care and education, $10,740 miscellaneous, and $169,080 overall
  Fact 0.10: Dual-parent families with before-tax income of $59,410 to $102,870 have an average before-tax income of $79,940
  Fact 0.11: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 0 to 2 spend $3,920 on housing, $1,405 on food, $1,690 on transport, $760 on clothing, $850 on health, $2,860 on child care and education, $890 on miscellaneous, totaling $12,370
  Fact 0.12: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 3 to 5 spend $3,920 on housing, $1,490 on food, $1,740 on transport, $610 on clothing, $800 on health, $2,740 on child care and education, $1,090 on miscellaneous, totaling $12,390
  Fact 0.13: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 6 to 8 spend $3,920 on housing, $2,100 on food, $1,860 on transport, $680 on clothing, $940 on health, $1,680 on child care and education, $1,110 on miscellaneous, totaling $12,290
  Fact 0.14: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 9 to 11 spend $3,920 on housing, $2,400 on food, $1,870 on transport, $710 on clothing, $1,000 on health, $2,110 on child care and education, $1,100 on miscellaneous, totaling $13,110
  Fact 0.15: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 12 to 14 spend $3,920 on housing, $2,580 on food, $1,990 on transport, $840 on clothing, $1,410 on health, $1,910 on child care and education, $1,170 on miscellaneous, totaling $13,820
  Fact 0.16: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 15 to 17 spend $3,920 on housing, $2,570 on food, $2,150 on transport, $900 on clothing, $1,330 on health, $2,400 on child care and education, $1,050 on miscellaneous, totaling $14,320
  Fact 0.17: Dual-parent families with before-tax income of $59,410 to $102,870 have totals across all age groups of $70,560 housing, $37,620 food, $33,900 transport, $13,500 clothing, $18,990 health, $41,100 child care and education, $19,230 miscellaneous, and $234,900 overall
  Fact 0.18: Dual-parent families with before-tax income over $102,870 have an average before-tax income of $180,040
  Fact 0.19: Dual-parent families with before-tax income over $102,870 and a child aged 0 to 2 spend $7,100 on housing, $1,900 on food, $2,550 on transport, $1,050 on clothing, $980 on health, $5,090 on child care and education, $1,790 on miscellaneous, totaling $20,460
  Fact 0.20: Dual-parent families with before-tax income over $102,870 and a child aged 3 to 5 spend $7,100 on housing, $2,000 on food, $2,610 on transport, $880 on clothing, $930 on health, $4,970 on child care and education, $1,990 on miscellaneous, totaling $20,480
  Fact 0.21: Dual-parent families with before-tax income over $102,870 and a child aged 6 to 8 spend $7,100 on housing, $2,630 on food, $2,730 on transport, $970 on clothing, $1,080 on health, $3,910 on child care and education, $2,000 on miscellaneous, totaling $20,420
  Fact 0.22: Dual-parent families with before-tax income over $102,870 and a child aged 9 to 11 spend $7,100 on housing, $2,980 on food, $2,730 on transport, $1,010 on clothing, $1,150 on health, $4,350 on child care and education, $2,000 on miscellaneous, totaling $21,320
  Fact 0.23: Dual-parent families with before-tax income over $102,870 and a child aged 12 to 14 spend $7,100 on housing, $3,190 on food, $2,860 on transport, $1,170 on clothing, $1,610 on health, $4,700 on child care and education, $2,070 on miscellaneous, totaling $22,700
  Fact 0.24: Dual-parent families with before-tax income over $102,870 and a child aged 15 to 17 spend $7,100 on housing, $3,180 on food, $3,020 on transport, $1,280 on clothing, $1,520 on health, $6,460 on child care and education, $1,950 on miscellaneous, totaling $24,510
  Fact 0.25: Dual-parent families with before-tax income over $102,870 have totals across all age groups of $127,800 housing, $47,640 food, $49,500 transport, $19,080 clothing, $21,810 health, $88,440 child care and education, $35,400 miscellaneous, and $389,670 overall

Retrieved items:
<item 1>
Cost of raising a child
970 1,350 580 710 1,910 630 9,520 12 to 14 2,990 2,130 1,480 690 1,090 1,110 700 9,960 15 to 17 2,990 2,120 1,630 730 1,010 1,290 580 9,970 Total 53,820 31,050
24,630 11,130 14,070 23,640 10,740 169,080 Before - tax income : $59,410 to $102,870 ( Average = $79,940 ) 0 to 2 3,920 1,405 1,690 760 850 2,860 890 12,370 3
to 5 3,920 1,490 1,740 610 800 2,740 1,090 12,390 6 to 8 3,920 2,100 1,860 680 940 1,680 1,110 12,290 9 to 11 3,920 2,
</item 1>

<item 2>
Cost of raising a child
Cost of raising a child - wikipedia Cost of raising a child Jump to : navigation , search The cost of raising a child varies from country to country . The cost
of raising a child is usually determined according to a formula that accounts for major areas of expenditure , such as food , housing , and clothing . However ,
any given family 's actual expenses may differ from the estimates . For example , the rent on a home does not usually change when the tenants have another child
, so the family 's housing costs may remain the same . In other cases , the home may be too small , in which case the family might move to a larger home at a
higher cost . Contents ( hide ) 1 Developing countries 2 United Kingdom 3 United States 3.1 Dual - Parent Family - USDA Average Spending per Child ( not the
basic cost of raising ) 3.2 Single - Parent Family - USDA Average Spending per Child ( not the basic cost of raising ) 4 India 5 See also 6 References 7
External links Developing countries ( edit ) According to Globalissues.org , `` Almost half the world -- over three billion people -- live on less than $2.50 a
day . ''
</item 2>

<item 3>
Cost of raising a child
Results have been weighted to nationally representative criteria United States ( edit ) The tax exemption per child is $3,900 in 2013 which is based on the
basic cost of raising a child . Plus there is a tax credit up to $1000 for each child. citation needed Based on a survey by the U.S. Department of Agriculture ,
the table below shows the estimated Average Spending on Children by Families . The data comes from the Consumer Expenditure Survey by the U.S. Department of
Labor , conducted from 2005 - 06 . The figures have been updated to 2011 dollars using the Consumer Price Index . However , some dispute the numbers as being
biased high for political reasons ( e.g. , Texas A&M University Finance Professor H. Swint Friday : `` The numbers , reported by the U.S. Department of
Agriculture , are outrageously misleading . Often government statistics are produced for political objectives that cause the research methodology to be biased
toward finding the highest dollar amount to support the objective . '' ) . These figures from the USDA go up to age 18 , and do not include any college or
university education .
</item 3>

<item 4>
Cost of raising a child
Berry Brazelton Tanya Byron Bryan Caplan Rudolf Dreikurs David Elkind Jo Frost Haim Ginott Thomas Gordon Alan E. Kazdin Truby King Annette Lareau Penelope Leach
Madeline Levine William Sears B.F. Skinner Benjamin Spock Baby and Child Care Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Cost_of_raising_a_child&oldid=788344537 '' Categories : Parenting Family Marriage Demographic economics Talk Contents
About Wikipedia Add links This page was last edited on 30 June 2017 , at 22 : 40 . About Wikipedia
</item 4>

<item 5>
Cost of raising a child
Single - Parent Family - USDA Average Spending per Child ( not the basic cost of raising ) ( edit ) Single - Parent Family - USDA Average Spending per Child (
not the basic cost of raising ) Age of Child Housing Food Transport . Clothing Health Child care / Education Misc . Total Before - tax income : Less than
$40,410 ( Average = $18,350 ) 0 to 2 2,840 1,400 680 410 520 1,400 510 7,760 3 to 5 2,840 1,370 920 330 600 1,940 610 8,610 6 to 8 2,840 1,830 1,030 340 670
1,940 780 8,450 9 to 11 2,840 2,010 1,060 400 620 1,360 740 9,030 12 to 14 2,840 2,150 1,130 420 940 1,120 840 9,440 15 to 17 2,840 2,270 1,
</item 5>

<item 6>
The cost of raising a child varies by country, income, family structure, and household needs; estimates cover essentials such as housing, food, clothing,
transport, health, and childcare. UNICEF-based estimates put developing-country costs at about US$900 annually, or $16,200 through age 17. UK estimates put
birth-to-21 costs at £231,843. US USDA estimates through age 18 range from $157,410–$333,420 for single parents and $
</item 6>

<item 7>
Cost of raising a child
110 12,290 9 to 11 3,920 2,400 1,870 710 1,000 2,110 1,100 13,110 12 to 14 3,920 2,580 1,990 840 1,410 1,910 1,170 13,820 15 to 17 3,920 2,570 2,150 900 1,330
2,400 1,050 14,320 Total 70,560 37,620 33,900 13,500 18,990 41,100 19,230 234,900 Before - tax income : More than $102,870 ( Average = $180,040 ) 0 to 2 7,100
1,900 2,550 1,050 980 5,090 1,790 20,460 3 to 5 7,100 2,000 2,610 880 930 4,970 1,990 20,480 6 to 8 7,100 2,630 2,
</item 7>

<item 8>
Cost of raising a child
- from Reuters , retrieved August 5 , 2012 . `` Cost of raising children not as high as government would have you believe '' - from caller.com , retrieved March
31 , 2013 . `` Cost of Raising Children in the US '' - from Globe Life Insurance , retrieved September 11 ,
</item 8>

<item 9>
Cost of raising a child
880 3,080 2,370 650 1,560 4,150 1,980 19,670 15 to 17 5,880 3,220 2,370 730 1,550 5,010 1,810 20,570 Total 105,840 48,390 40,140 10,830 22,410 72,810 33,000
333,420 All numbers are in US dollars . India ( edit ) Based on an estimate by Economic Times in April 2011 , the cost of raising a child from birth to age of
majority ( 21 Years ) for a middle to upper - middle income family comes to about ₹ 55 lakh ( US $87,000 ) in total . Cost break up is as follows : Cost of
raising a child in India ( as of April , 2011 ) Expenditure Class Estimated Cost ( Rs .
</item 9>

<item 10>
Cost of raising a child
Lakh ) % of Cost Education 25.19 46 % Housing 10.40 19 % Entertainment 6.57 12 % Clothing 3.29 6 % Food 2.74 5 % Transportation 2.74 5 % Healthcare 2.19 4 %
Others 1.64 3 % Total 54.75 100 % Note : Estimate assumes cost of birth , but does n't consider any major illness in child . See also ( edit ) Only child Child
care Child support Childfree Cost of living Demographic economics Family economics Family planning Family values Single parent Middle class squeeze References (
edit ) Jump up ^ Shah , Anup ( September 20 , 2010 ) . `` Poverty Facts and Stats '' . Global Issues . Retrieved August 5 , 2012 . ^ Jump up to : State of the
World 's Children , 2005 , UNICEF Jump up ^ Martin Ravallion , Shaohua Chen and Prem Sangraula , Dollar a day revisited , World Bank , May 2008 Jump up ^ ``
Cost of a child LV = '' . www.lv.com .
</item 10>

<item 11>
Cost of raising a child
retrieved September 11 , 2013 ( hide ) Parenting Types Adoptive Alloparenting Complex family Coparenting Foster care Kommune 1 Noncustodial Nuclear family
Orphaned Shared Single parent Blended family Surrogacy In loco parentis Theories Areas Attachment theory Applied behavior analysis Behaviorism Child development
Cognitive development Developmental psychology Human development Love Maternal bond Nature versus nurture Parental investment Paternal bond Pediatrics Social
psychology Styles Attachment parenting Concerted cultivation Gatekeeper parent Helicopter parent Nurturant parenting Slow parenting Soccer mom Strict father
model Taking Children Seriously Work at home parent Techniques After - school activity Allowance Bedtime Child care Co-sleeping Homeschooling Latchkey kid
Parent Management Training Play ( date ) Role model Spoiled child Television Toy ( educational ) Discipline Blanket training Corporal punishment in the home
Curfew Grounding Tactical ignoring Time - out Abuse Child abandonment Child abuse Child labour Child neglect Cinderella effect Incest Narcissistic parent
Parental abuse by children Parental alienation Legal and social aspects Child support Cost of raising a child Marriage Parental responsibility Deadbeat parent
Paternity Disownment Experts T.
</item 11>

<item 12>
Minimum wage in the United States
Former President Bill Clinton advocated raising the minimum wage in 2014 : `` I think we ought to raise the minimum wage because it does n't just raise wages
for the three or four million people who are directly affected by it , it bumps the wage structure everywhere ... The estimates are that 35 million Americans
would get a pay raise if the federal minimum wage was raised ... If you ( raise the minimum wage ) in a phased way , it always creates jobs . Why ? Because
people who make the minimum wage or near it are struggling to get by , they spend every penny they make , they turn it over in the economy , they create jobs ,
they create opportunity , and they take better care of their children . It 's just the right thing to do , but it 's also very good economics . '' Polls ( edit
) The Pew Center reported in January 2014 that 73 % of Americans supported raising the minimum wage from $7.25 to $10 . By party , 53 % of Republicans and 90 %
of Democrats favored this action .
</item 12>

<item 13>
Cost of raising a child
Nor does it offer any spending estimates if the child remains in the home as a dependent after the age of 18 . Both tables are for the United States overall ,
not based on any specific region in the country . Dual - parent family - USDA Average spending per child ( not the basic cost of raising ) ( edit ) Dual -
Parent Family - USDA Average Spending per Child ( not the basic cost of raising ) Age of Child Housing Food Transport . Clothing Health Child Care / Education
Misc . Total Before - tax income : Less than $59,410 ( Average = $38,000 ) 0 to 2 2,990 1,160 1,170 640 630 2,040 420 9,050 3 to 5 2,990 1,260 1,230 500 590
1,910 620 9,100 6 to 8 2,990 1,710 1,350 570 660 1,290 630 8,760 9 to 11 2,990 1,970 1,350 580 710 1,910 630 9,
</item 13>

<item 14>
Minimum wage in the United States
Thus , employers may accept lower profits , raise their prices , or both . If prices increase , consumers may demand a lesser quantity of the product ,
substitute other products , or switch to imported products , due to the effects of price elasticity of demand . Marginal producers ( those who are barely
profitable enough to survive ) may be forced out of business if they can not raise their prices sufficiently to offset the higher cost of labor . Federal
Reserve Bank of Chicago research from 2007 has shown that restaurant prices rise in response to minimum wage increases . However , there are studies that show
that higher prices for products due to increased labor cost are usually only by about 0.4 % of the original price . Effects on crime ( edit ) A 2016 White House
report based on `` back of envelope calculations and literature review '' argued that higher hourly wages led to less crime . The study by the Council of
Economic Advisers calculated that `` raising the minimum wage reduces crime by 3 to 5 percent . '' To get those numbers , the study assumed that `` such a
minimum wage increase would have no employment impacts , with an employment elasticity of 0.1 the benefits would be somewhat lower . ''
</item 14>

<item 15>
Cost of raising a child
This statistic includes children . Based on UNICEF statistics , in developing countries the cost is roughly US $ 900 for raising a child for a year , and US
$16,200 for raising a child from birth to age 17 . ( This calculation is difficult , since families in developing countries often do not operate with currency ,
but barter or trade to provide for their children . ) Half of all children in the world live in poverty . United Kingdom ( edit ) The annual LV = ( Liverpool
Victoria ) Cost of a Child report calculates the cost of raising a child from birth to 21 years old . The latest report puts the cost as £ 231,843 . The Cost of
a child calculations , from birth to 21 years , were compiled by the Centre of Economic and Business Research ( CEBR ) for LV = in December 2015 and are based
on the cost for the 21 - year period to December 2015 . Additional research was conducted by Opinium Research LLP from 22 to 27 January 2016 . The total sample
size was 1,000 UK adults with children under the age of 18 and was conducted online .
</item 15>

<item 16>
In 2017, Democrats proposed raising the federal minimum wage to $15 by 2024, while several states enacted increases. Inflation has sharply eroded the federal
wage’s purchasing power since 1984. Research on increases’ effects is divided: some predict job losses, while many studies find little employment impact. Higher
wages may modestly raise prices and growth, reduce inequality and poverty, and possibly crime; budget effects are uncertain. Public support often crosses party
lines, though Republicans generally oppose increases
</item 16>

<item 17>
Cost of raising a child
480 6 to 8 7,100 2,630 2,730 970 1,080 3,910 2,000 20,420 9 to 11 7,100 2,980 2,730 1,010 1,150 4,350 2,000 21,320 12 to 14 7,100 3,190 2,860 1,170 1,610 4,700
2,070 22,700 15 to 17 7,100 3,180 3,020 1,280 1,520 6,460 1,950 24,510 Total 127,800 47,640 49,500 19,080 21,810 88,440 35,400 389,670 All numbers are in US
dollars . Also notice that the dual parent and solo parent charts use different income ranges so that direct comparison between the two should be undertaken
with care .
</item 17>

<item 18>
Cost of raising a child
www.lv.com . Retrieved 2016 - 06 - 27 . Jump up ^ Friday , H. Swint ( July 20 , 2007 ) . `` Cost of raising children not as high as government would have you
believe '' . caller.com . Retrieved March 31 , 2013 . Jump up ^ http://abcnews.go.com/Business/page?id=4019746 ^ Jump up to : Lino , Mark . `` Expenditures on
Children by Families , 2011 ( Miscellaneous Publication Number 1528 - 2011 ) '' ( PDF ) . United States Department of Agriculture , Center for Nutrition Policy
and Promotion . Retrieved August 5 , 2012 . Jump up ^ `` How much it cost to raise a child '' ( pdf ) . report . Economic Times . 18 April 2011 . Retrieved 13
July 2016 . External links ( edit ) `` Raising that ' 07 baby will cost $204,060 in U.S. '' - from Reuters , retrieved August 5 , 2012 .
</item 18>

<item 19>
Minimum wage in the United States
Since 1984 , the purchasing power of the federal minimum wage has decreased . Measured in real terms ( adjusted for inflation ) using 1984 dollars , the real
minimum wage was $3.35 in 1984 , $2.33 in 1994 , $1.84 in 2004 , and $1.46 in 2014 . If the minimum wage had been raised to $10.10 in 2014 , that would have
equated to $4.40 in 1984 dollars . This would have been equal to a 31 % increase in purchasing power , despite the nominal value of the minimum wage increasing
by 216 % in the same time period . Economic effects ( edit ) The economic effects of raising the minimum wage are controversial . Adjusting the minimum wage may
affect current and future levels of employment , prices of goods and services , economic growth , income inequality , and poverty . The interconnection of price
levels , central bank policy , wage agreements , and total aggregate demand creates a situation in which conclusions drawn from macroeconomic analysis are
highly influenced by the underlying assumptions of the interpreter .
</item 19>

<item 20>
Cost of raising a child
440 15 to 17 2,840 2,270 1,130 460 930 880 670 9,180 Total 51,120 33,090 17,850 7,080 12,840 22,980 12,450 157,410 Before - tax income : $59,410 or more (
Average = $107,820 ) 0 to 2 5,880 2,080 1,920 590 980 3,670 1,650 16,770 3 to 5 5,880 2,070 2,160 500 1,090 4,210 1,750 17,660 6 to 8 5,880 2,680 2,260 530
1,180 3,350 1,930 17,810 9 to 11 5,880 3,000 2,300 610 1,110 3,880 1,880 18,660 12 to 14 5,880 3,080 2,370 650 1,560 4,
</item 20>
=== END ITEM id=7675f97533b89f9a ===

=== ITEM id=83f29f430066fedb ===
Gold sentences and facts:
Sentence 0: Todos Me Miran (""Everyone looks at me"") is a single from the Mexican artist Gloria Trevi reaching number 32 on Latin charts, and becoming a club anthem that confirmed Trevi's status as a gay icon.
  Fact 0.0: Todos Me Miran ('Everyone looks at me') is a single from the Mexican artist Gloria Trevi.
  Fact 0.1: Todos Me Miran reached number 32 on Latin charts.
  Fact 0.2: Todos Me Miran became a club anthem.
  Fact 0.3: Todos Me Miran confirmed Trevi's status as a gay icon.
Sentence 1: Gloria Trevi (] ; born Gloria de los Ángeles Treviño Ruiz on February 15, 1968) is a Mexican singer and songwriter.
  Fact 1.0: Gloria Trevi was born Gloria de los Angeles Trevino Ruiz.
  Fact 1.1: Gloria Trevi was born on February 15, 1968.
  Fact 1.2: Gloria Trevi is a Mexican singer.
  Fact 1.3: Gloria Trevi is a Mexican songwriter.

Retrieved items:
<item 1>
Todos Me Miran
Todos Me Miran (""Everyone looks at me"") is a single from the Mexican artist Gloria Trevi reaching number 32 on Latin charts, and becoming a club anthem that
confirmed Trevi's status as a gay icon.

 The song, as interpreted in the music video, is about a young man who dares to crossdress in spite of society's opinions.
</item 1>

<item 2>
Premio Lo Nuestro 2003
In the Regional Mexican, Pilar Montenegro took three awards for Regional Mexican Song of the Year, Pop Song of the Year ("Quitame Ese Hombre"), and for Best
Regional Mexican Female Artist.

 In the tropical genre, Celia Cruz took home with four great awards of the night for Best Salsa Performance, Best Tropical Female Artist, Best Tropical Song of
the year and Tropical Album of the Year.

 At the night, the greatest performance was a medley of top Latin hits from the last 15 years, performed by the artists that made them famous, including Vikki
Carr, Son by Four, Los Ilegales, La Mafia, Luis Enrique, Wilfrido Vargas and Olga Tañón.

 There was a great tribute to Celia Cruz by the world-famous salsa group "Fania All-Stars", of which Cruz was a member during the 1970s, reunited for an
exclusive performance that rocked the house.
</item 2>

<item 3>
Rosa Venus
Rosa Venus is a Rock en español album recorded by Mexican rock band Fobia.

 The album was released on July 26, 2003.

 Songs include "Hoy tengo miedo", previously recorded their previous album "Wow 87*04", "No eres yo", and "200 Sabados".

 This is Fobia's first full-length album since Amor Chiquito of 1995.
</item 3>

<item 4>
La Trayectoria (Gloria Trevi album)
La Trayectoria (In English: The Trajectory) is a 2006 double live CD and multimedia DVD release by the Mexican singer Gloria Trevi.

 The DVD includes scenes from parts of the tour from the Palacio de los Deportes of the Mexico City and The Arena Monterrey and the CD includes four new songs
like: "Todos Me Miran" (They All Look At Me) is the first single compilation study of Mexican singer "Gloria Trevi", this is an unreleased song from the album.
</item 4>

<item 5>
De Contrabando
"De Contrabando" ("Smuggled") is a song written by Joan Sebastian.

 It was first performed by Mexican singer Imelda, and included on her album "Aparentemente", released in 1991.

 Six years later, was performed by fellow Mexican singer Zayda Y Los Culpables and released by Musart Records as the second single from her self-titled album in
1997.

 Mexican-American singer Jenni Rivera recorded a cover version for her studio album "Parrandera, Rebelde y Atrevida".

 "De Contrabando" was released as the second single from the album in 2006.

 In the United States, the song peaked at number fourteen on the "Billboard" Hot Latin Songs chart and number one on the "Billboard" Regional Mexican Songs
chart.

 The song was nominated for a Lo Nuestro Award for Regional Mexican Song of the Year at the 2007 Lo Nuestro Awards.

 Rivera was also recognized for Regional Mexican Female Artist of the Year.

 Rivera was also awarded Regional Mexican Airplay Song of the Year for at the 2007 Latin "Billboard" Music Awards.
</item 5>

<item 6>
Premio Lo Nuestro 2003 marked the awards’ 15th anniversary, hosted by Marco Antonio Regil and Adal Ramones. Juanes and Celia Cruz each won four awards; Pilar
Montenegro won three. Highlights included a 15-year Latin-hits medley and Fania All-Stars’ tribute to Cruz. The remaining entries cover Madonna songs and
videos; Gloria Trevi’s career and albums; Luis Miguel’s *Todos Los Romances*; chart histories and
</item 6>

<item 7>
Columba Domínguez
Columba Domínguez Adalid (March 4, 1929 – August 13, 2014) was a Mexican actress, singer, and painter.

 Considered a crucial figure in the Golden Age of Mexican cinema, she was one of the muses of the film director Emilio Fernández, with whom she was romantically
linked for several years.

 She is remembered particularly for her performance in the film "Pueblerina" (1949), which is considered one of the jewels of the Mexican Cinema.
</item 7>

<item 8>
Looking Through Your Eyes
"Looking Through Your Eyes" is the lead single for the by American country pop recording artist LeAnn Rimes.

 The song placed at number four on the Adult Contemporary charts, number 18 on the "Billboard" Hot 100 chart, and number 38 in the UK.

 The song was also featured on Rimes' album "Sittin' on Top of the World".

 The song was performed on screen as a duet by The Corrs with Bryan White.

 Andrea Corr provided the singing voice for the female lead of Kayley and Bryan White provided the singing voice for the male lead of Garrett.

 It was also performed by David Foster as an instrumental on the soundtrack.
</item 8>

<item 9>
Tu Ángel de la Guarda
Tu Ángel de la Guarda ("Your guardian angel") is Gloria Trevi's second album, and it contained one of her signature songs and her most widely known hit, "Pelo
Suelto".

 It also contained other hit songs such as "Tu angel de la guarda", "Ya no", "Virgen de las virgenes", and "Hoy me ire de casa".

 This album was very controversial different from other artists' albums such as Lucero.

 "Virgen de las virgenes" mocked girls who said they were virgins but had actually lost their virginity, and "¡Ya no!"

 went against the machismo movement of México.

 Following the release of the album, Gloria was working hard in promoting radio, television and print media.

 Trevi first traveled abroad visiting American Union countries, Puerto Rico, Argentina, Colombia, Guatemala, Venezuela, Costa Rica, and received a Gold and
Platinum for high sales achieved.
</item 9>

<item 10>
Todos Los Romances
Todos Los Romances (English: "All the Romances" ) is a three-disc compilation album by Mexican singer Luis Miguel.

 Released on 11 August 1998 by WEA Latina, the record features the three previously released "Romance"-themed albums in which Miguel covered classic boleros in
each of them: "Romance" (1991), "Segundo Romance" (1994), and "Romances" (1997).

 An editor for AllMusic rated the album four of five stars.

 Commercially, "Todos Los Romances" peaked at number four in Spain and was certified double Platinum in the country.

 It also achieved Gold status in Argentina and peaked at number 12 on the "Billboard"'s Top Latin Albums in the United States.
</item 10>

<item 11>
No eres tú, soy yo
No eres tú, soy yo (English: It's not you, it's me ) is a 2010 Mexican romantic comedy directed by Alejandro Springall starring Eugenio Derbez, Alejandra Barros
and Martina García and based on the Argentinean film "No sos vos, soy yo" (2004), written by Juan Taratuto.

 It was produced by Matthias Eherenberg and filmed in Mexico City.
</item 11>

<item 12>
Rasel
Rafael Abad Anselmo (born in Seville, Spain on December 23, 1981) better known by his stage name Rasel, is a Spanish singer, with various influences including
rap, reggae, R&B and dance music.

 His debut was with "Publicidad engañosa" in 2007.

 His biggest commercial success is the 2012 hit "Me pones tierno" featuring Carlos Baute reaching #6 on the Spanish Singles Chart.

 He is signed to Warner Music.
</item 12>

<item 13>
A Cambio de Que
"A Cambio de Que" (In Exchange for What) is a song written by Xavier Santos Córtes and first performed by Mexican singer Marisela from her studio album
"Completamente Tuya".

 The song has been covered by several artists which have ranked on the music charts.

 Latin pop band Corvo covered the song in 1999 which reached #18 on the Hot Latin Songs chart in the United States.

 Mexican band Palomo's cover peaked at #31 on the Regional Mexican Airplay chart.

 American singer Huey Dunbar recorded "A Cambio de Que" on his debut studio album "Yo Si Me Enamore" (2001).

 This version peaked at #16 on the Tropical Songs chart.

 Mexican duranguense band Alacranes Musical covered the song on the album of the same name in 2004 which reached #25 on the Regional Mexican Airplay chart.
</item 13>

<item 14>
Mexico Espanol Airplay
Mexico Espanol Airplay is a record chart published weekly by "Billboard" magazine for Spanish language singles released in Mexico.

 According to "Billboard"' s electronic database, the first chart was published on October 1, 2011, with the track "Amor Clandestino" by Mexican band Maná at
number one; in the same year, fellow Mexican duo Jesse & Joy reached the top of the chart with their single "¡Corre!

", the first of their six number-one singles in the chart, the most for any act. "

¡Corre!"

 also won the Latin Grammy Awards for Record of the Year and Song of the Year in 2012.

 Starting on December 1, 2012, Mexican singer Thalía spent 10 non-consecutive weeks at number-one with "Manías", the first single from the album "Habítame
Siempre", which won the Lo Nuestro Award for Pop Album of the Year. "

Hoy Tengo Ganas de Ti" by Mexican artist Alejandro Fernández and American singer Christina Aguilera reached number-one in 2013, and also peaked at number four
in Spain.
</item 14>

<item 15>
Dirty Dancer
"Dirty Dancer" is a song by Spanish recording artist Enrique Iglesias and American recording artist Usher, recorded for Iglesias' sixth studio album,
"Euphoria", and included on Usher's EP "Versus".

 A remix of the song, which features American rapper Lil Wayne and American singer Nayer, was released on 9 May 2011 by Universal Music Group as the sixth
single from "Euphoria".

 Written by the two singers with Evan Bogart, Erika Nuri and David Quiñones and producer RedOne, "Dirty Dancer" is a dance-pop song with rave music influences.
</item 15>

<item 16>
Morbo (band)
Morbo was a Mexican electronica/synthpop/ambient/alternative rock group formed by Juan Carlos Lozano.

 Lozano was one of the four founding members of Moenia, which originally included Juan Carlos Lozano as lead vocalist on 1997's debut album 'Moenia' and its
1998 companion remix album 'Moenia Mixes'.

 Despite the acclaimed success of 1997's Moenia and 1998's remix album, in itself a risky and previously-unheard of novelty in the Mexican music industry, and
due to disagreements between Lozano, Jorge Soto and Alejandro 'Midi' Ortega as to the creative route Moenia should take, Lozano decided to leave Moenia as
vocalist with original founding member Alfonso Pichardo returning as lead singer.

 Lozano then formed the perhaps less commercial, still synth-oriented, but more guitar-centered Morbo, whose musical vision first came to fruition in 2001's
eponymous "Morbo".
</item 16>

<item 17>
Gloria Trevi
Gloria Trevi (] ; born Gloria de los Ángeles Treviño Ruiz on February 15, 1968) is a Mexican singer and songwriter.
</item 17>

<item 18>
Fernando Fernández (actor)
Fernando Fernández "El Crooner de México" (1916–1999) was a Mexican actor and singer.

 He was born on November 9, 1916, in Monterrey, Mexico, and died in Mexico City, Mexico, on November 24, 1999.

 Fernando was the son of Eloisa Reyes.

 He was brother of the famous film director Emilio Fernández and actor Jaime Fernández.

 He was married to singer Lupita Palomera, who died in 2008.

 Fernando Fernández was known as "the Crooner of Mexico."
</item 18>

<item 19>
Premio Lo Nuestro 2003
Premio Lo Nuestro 2003 was the 15th anniversary of the awards.

 the show was hosted by Mexican presenters Marco Antonio Regil and Adal Ramones.

 Juanes, Thalía, Marc Anthony, Pilar Montenegro, Sin Bandera, Banda el Recodo and other Latin music greats gave electrifying performances.

 In the show, there was 36 awards winners with 135 nominations.

 In Pop genre, Awards was given for : Album of the Year, Best Male Artist, Best Female Artist, Best Group or duo, Best New Artist and Song of the Year.

 In Rock Genre : Best Rock Album and Best rock Performer of the Year.

 In Tropical genre : Best Tropical Album of the Year, Best Tropical Male Artist, Best Tropical Female Artist, Best Tropical Group or Duo of the Year, Best
Tropical New Artist, Tropical Song of the Year, Best Merengue Performance, Best Salsa Performance and Best Traditional Performance.

 Juanes was the biggest winner of night, took home four awards Best Pop Male Artist, Best Music Video, Best Rock Performance, and Pop Song of the Year .
</item 19>

<item 20>
Maria Katzarava
Maria Katzarava (born 1984) is an opera singer from Mexico who achieved international fame by winning first place in the Operalia competition in the opera and
zarzuela categories.

 Prior to this, she came to the attention of notable Mexican tenor Ramón Vargas, who helped her get a scholarship, and then won Mexico's Carlo Morelli national
singing competition in 2005, which earned her a debut at the Palacio de Bellas Artes.

 Since winning the Operalia competition, Katzarava has performed in Europe, where she currently lives, Asia and the Americas.

 She currently trains with soprano Mirella Freni.
</item 20>
=== END ITEM id=83f29f430066fedb ===
