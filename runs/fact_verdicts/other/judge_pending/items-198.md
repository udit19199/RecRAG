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

=== ITEM id=db1730ca18abb3dc ===
Gold sentences and facts:
Sentence 0: The Eagles and the Patriots met again in Super Bowl LII , following the 2017 season , with the Eagles taking their revenge 41 -- 33 .
  Fact 0.0: The Eagles and the Patriots met again in Super Bowl LII.
  Fact 0.1: Super Bowl LII followed the 2017 season.
  Fact 0.2: The Eagles took their revenge in Super Bowl LII.
  Fact 0.3: The Eagles won Super Bowl LII 41 to 33.

Retrieved items:
<item 1>
Super Bowl XXXIX
The Eagles failed to recover their ensuing onside kick attempt , with Christian Fauria catching the ball cleanly and sliding down to seal possession for New
England . The Patriots then played it safe by running the ball 3 times and forcing Philadelphia to use all of its timeouts . New England punter Josh Miller then
pinned the Eagles back at their own 4 - yard line with just 46 seconds left in the game . Philadelphia then tried one last desperate drive to win or tie the
game . But on first down , McNabb was pressured into making a rushed pass to Westbrook at the line of scrimmage . Instead of dropping the pass to stop the clock
, Westbrook made the mistake of catching the ball and was immediately tackled for no gain , keeping the clock running and forcing the Eagles to run back to the
line of scrimmage for their next play with no huddle . On second down , McNabb threw an incomplete pass intended for Owens . Finally on third down , McNabb
threw a pass that deflected off of the outstretched fingertips of Smith and into the arms of Harrison for an interception with nine seconds left .
</item 1>

<item 2>
Super Bowl XXXIX
The 19 yard gain , and a roughing - the - passer penalty on Philadelphia defensive lineman Corey Simon on the same play , set up kicker Adam Vinatieri 's 22 -
yard field goal with 8 : 43 left in the game to increase the score 24 -- 14 in favor of New England . In all three Patriots ' Super Bowl wins in the decade ,
they held a double digit lead in the 4th quarter . The Eagles responded with a long McNabb completion to Owens . However , after reaching the New England 36 -
yard line , McNabb fired a pass over the head of Dorsey Levens , where Tedy Bruschi was waiting to intercept it at the Patriots 24 - yard line . At this point ,
there was only 7 : 20 to play in the game , with the Patriots still up by 10 points . The Eagles did force New England to punt , and got the ball back at their
own 21 - yard line , but with 5 : 40 left in the game . The Eagles then drove 79 yards in 13 plays , however they used a full huddle for the entire drive .
</item 2>

<item 3>
New England (14–2) defeated Philadelphia (13–3) 24–21 in Super Bowl XXXIX, earning consecutive titles and its third championship in four years. After a 14–14
tie through three quarters, Corey Dillon’s touchdown and Adam Vinatieri’s field goal put the Patriots ahead. Donovan McNabb’s late touchdown pass to Greg Lewis
narrowed the gap, but Philadelphia’s comeback fell short. New England forced four turnovers; MVP Deion Branch had 133 yards and a
</item 3>

<item 4>
The Eagles’ rivalry with Washington dates to 1934, when Washington—then called the Boston Redskins—beat Philadelphia 6–0. Washington leads the series 85–76–6;
play has been close since 2010, and Philadelphia swept Washington in 2017 for the first time since 2013. The Eagles and Steelers, both founded in 1933, were
division rivals through 1966. After division and conference realignments, Pittsburgh moved to the AFC in
</item 4>

<item 5>
Super Bowl XXXIX was played February 6, 2005, at Alltel Stadium in Jacksonville, Florida. The New England Patriots defeated the Philadelphia Eagles 24–21,
winning their third championship in four seasons. Patriots wide receiver Deion Branch was named MVP. Attendance was 78,125, and Terry McAulay was the referee.
The Patriots were favored by seven points.
</item 5>

<item 6>
Philadelphia Eagles
Season records Main article : List of Philadelphia Eagles seasons Regular season record ( all - time ) : 568 -- 594 -- 26 Playoff record ( all - time ) : 22 --
21 ( last appearance after beating New England Patriots in Super Bowl LII ) Most points in a season : 474 points ( 2014 ) NFL championships won : 4 ( 3 before
the 1967 NFL - AFL merger created the Super Bowl ) Super Bowls won : 1 out of 3 appearances Passing leader ( all - time ) : Donovan McNabb -- 32,873 yards
Rushing leader ( all - time ) : LeSean McCoy -- 6,792 yards Receiving leader ( all - time ) : Harold Carmichael -- 8,978 yards Winningest coach ( all - time ) :
Andy Reid -- 130 wins Top player by approximate value ( all - time ) : Donovan McNabb -- 126 AV Rivalries New York Giants Main article : Eagles -- Giants
rivalry One of the NFL 's oldest , this rivalry began on October 15 , 1933 when the Giants defeated the newly founded Eagles 56 -- 0 .
</item 6>

<item 7>
After Christian Fauria secured Philadelphia’s failed onside kick, New England ran three times, used up the Eagles’ timeouts, and Josh Miller punted them back to
their 4-yard line with 46 seconds remaining. Philadelphia’s final drive stalled: Brian Westbrook caught a short pass and was tackled in bounds, McNabb then
missed Terrell Owens, and his next pass deflected off L.J. Smith into Rodney Harrison’s hands for an interception with nine seconds left.
</item 7>

<item 8>
Super Bowl XXXIX
It was the first time New England trailed during the entire postseason . On their ensuing drive , the Patriots moved the ball to the Eagles four - yard line ,
mainly on plays by running back Corey Dillon , who caught two screen passes for 29 yards and rushed for 25 . But quarterback Tom Brady fumbled the ball on a
fake handoff Play - action pass and Philadelphia defender Darwin Walker recovered it . However , the Eagles could not take advantage of the turnover and had to
punt after 3 plays . Eagles punter Dirk Johnson 's punt went just 29 yards , giving the Patriots the ball at Philadelphia 's 37 - yard line . The Patriots then
drove 37 yards to score on Brady 's 4 - yard pass to receiver David Givens with 1 : 10 remaining in the period , tying the game 7 -- 7 by halftime . It was only
the second halftime tie in Super Bowl history and the first time both of the game 's first two quarters ended tied .
</item 8>

<item 9>
Philadelphia Eagles
Foles had his best game since week 15 and threw for 352 passing yards and 3 touchdowns including an impressive flea flicker touchdown pass . This win marked the
franchise 's third Super Bowl appearance and a berth in Super Bowl LII for a 2005 rematch against Tom Brady and the New England Patriots . With Foles at the
helm , the Eagles started off the game strong , leading the Patriots 22 -- 12 at halftime . In the second half the Patriots gained momentum and for the first
time took the lead in the 4th quarter 33 -- 32 . The Eagles rallied back and scored an 11 - yard Touchdown to tight end Zach Ertz . Later the Eagles converted
on a 46 - yard field goal by Jake Elliott to lead 41 -- 33 . On the final play of the game with 9 seconds left , Brady threw a hail - mary pass directed toward
tight end Rob Gronkowski which was bobbled by Patrick Robinson before being dropped in the end - zone as time expired , securing the win for the Eagles 41 -- 33
, and ending the 58 - year long championship drought .
</item 9>

<item 10>
The Philadelphia Eagles’ history features notable moments including the Fog Bowl, “4th and 26,” the Philly Special, and Super Bowl XXXIX. Their rivals include
the Cowboys, Giants, Redskins, and Steelers. They have 13 division, four conference, and four league championships, including Super Bowl LII in 2017. Retired
numbers include 5, 15, 20, 40, 44, 60, 70, 92, and 99. They
</item 10>

<item 11>
On February 6, 2005, the New England Patriots defeated the Philadelphia Eagles 24–21 at Jacksonville’s Alltel Stadium, earning their third Super Bowl title in
four seasons. After a 14–14 tie entering the fourth quarter, Corey Dillon scored and Adam Vinatieri added a field goal. Donovan McNabb’s late touchdown to Greg
Lewis brought Philadelphia within three, but the Patriots held on. McNabb threw three interceptions; Tom Brady passed for 236 yards and two touchdowns.
</item 11>

<item 12>
The Philadelphia Eagles, nicknamed “The Birds,” have competed since 1933, except as the Phil-Pitt “Steagles” in 1943. They belong to the NFL’s NFC East. Their
championships include NFL titles in 1948, 1949, and 1960, and Super Bowl LII in 2017. They have won four conference titles, 13 division titles, and made 25
playoff appearances. Retired numbers include 5, 15,
</item 12>

<item 13>
Philadelphia Eagles
Philadelphia Eagles . September 9 , 2016 . Retrieved September 17 , 2017 . Jump up ^ `` Philadelphia Eagles Team Capsule '' ( PDF ) . 2017 Official National
Football League Record and Fact Book . National Football League . August 22 , 2017 . Retrieved September 17 , 2017 . Jump up ^ `` Top 10 NFL Rivalries Of All
Time : No. 4 Giants - Eagles '' . Sports Illustrated . December 15 , 2005 . Retrieved September 17 , 2017 . Jump up ^ Chadiha , Jeffri ( October 31 , 2007 ) .
`` Ranking the NFL 's best rivalries : Where does Colts - Pats fit ? '' . ESPN.com . Retrieved April 12 , 2008 . Jump up ^ Bryan , Dave ( September 20 , 2016 )
. `` After 8 Straight Losses , Steelers Looking For Philadelphia Freedom Sunday Against Eagles '' . SteelersDepot.com . Retrieved September 17 , 2017 .
</item 13>

<item 14>
In Super Bowl XXXIX, New England led Philadelphia 24–14 late after Adam Vinatieri’s 22-yard field goal. Donovan McNabb’s next drive ended in an interception by
Tedy Bruschi. The Eagles later drove 79 yards in 13 plays, but Tom Brady ran out the clock. The Patriots won 24–21 on February 6, 2005, securing their third
Super Bowl title in four years.
</item 14>

<item 15>
The Philadelphia Eagles, founded in 1933 and based in Philadelphia, Pennsylvania, have played at several stadiums, including Lincoln Financial Field. They have
won 13 division titles, four conference championships (1960, 1980, 2017 and others listed), and four league championships: 1948, 1949, 1960 and Super Bowl LII
in 2017. Their rivalries include the Cowboys, Giants, Washington and Steelers. The franchise is known for traditions, memorable
</item 15>

<item 16>
Philadelphia Eagles
ESPN.com placed Eagles fans fourth in the league in its 2008 survey , citing the connection between the team 's performance and the mood of the city . The last
home game which was blacked out on television in the Philadelphia market as a result of not being sold out was against the Arizona Cardinals on Sunday ,
September 12 , 1999 , which was Andy Reid 's first home game as new head coach of the Eagles . The studies note that -- win or lose -- Eagles fans can be
counted on to pack their stadium . As of August 2008 , the team had sold out 71 consecutive games , and 70,000 were on the team 's waiting list for season
tickets . Despite finishing with a 6 -- 10 record in the 2005 season , the Eagles ranked second in the NFL in merchandise sales , and single - game tickets for
the next season were sold out minutes after phone and Internet lines opened . Eagles fans have also been known to chant the famous , `` E-A-G-L-E-S -- Eagles !
! ''
</item 16>

<item 17>
Philadelphia Eagles
During their bye , the Eagles signed former Giants offensive tackle Will Beatty and former Saints linebacker Dannell Ellerbe to not only add depth but also
players with Super Bowl experiences . Coming off of the bye week , the Philadelphia Eagles entered a Sunday night showdown with the defending NFC East champion
Dallas Cowboys . The Eagles came out sluggish and trailed 9 -- 7 at the half . The team exploded in the second half though , rattling off 30 unanswered points
to soundly defeat their rival by a final score of 37 -- 9 . The Eagles were rolling on a nine - game winning streak after a huge blowout win over the Chicago
Bears . The Eagles traveled to Seattle in Week 13 in a huge Sunday Night showdown against Russell Wilson and the Seattle Seahawks . The Eagles struggled
throughout the whole game , blowing many scoring opportunities and allowing Wilson to throw 3 touchdowns . The Eagles lost 24 -- 10 , ending their win streak .
However , the Eagles bounced back in Week 14 win over the Los Angeles Rams in a tough 43 -- 35 win . However , Carson Wentz left the game in the third quarter
with a knee injury .
</item 17>

<item 18>
New England fell behind for the first time in its postseason run. After Corey Dillon helped drive the Patriots to Philadelphia’s 4-yard line, Tom Brady fumbled
and Eagles defender Darwin Walker recovered. Philadelphia went three-and-out, and a 29-yard punt gave New England possession at the Eagles’ 37. Brady then threw
a 4-yard touchdown to David Givens with 1:10 left in the half, tying the score 7–7. It was only the second halftime tie
</item 18>

<item 19>
Super Bowl XXXIX
Super Bowl XXXIX - wikipedia Super Bowl XXXIX Jump to : navigation , search Super Bowl XXXIX New England Patriots ( AFC ) Philadelphia Eagles ( NFC ) 24 21
Total NE 0 7 7 10 24 PHI 0 7 7 7 21 Date February 6 , 2005 ( 2005 - 02 - 06 ) Stadium Alltel Stadium , Jacksonville , Florida MVP Deion Branch , Wide Receiver
Favorite Patriots by 7 Referee Terry McAulay Attendance 78,125 Future Hall of Famers Patriots : None Eagles : Brian Dawkins , Terrell Owens Ceremonies National
anthem The combined choirs of the U.S. Military Academy , the U.S. Naval Academy , the U.S. Air Force Academy , and the U.S. Coast Guard Academy , and U.S. Army
Herald Trumpets .
</item 19>

<item 20>
Super Bowl XXXIX
For the Eagles , with the loss , the city of Philadelphia would not see its first championship since the 76ers swept the 1983 NBA Finals until the next time
their city 's teams played for a championship , when the Phillies won the 2008 World Series . The Eagles did not return to the Super Bowl until 2017 , also with
a 13 - 3 record , and defeating the Falcons and Vikings in the playoffs . The Eagles and the Patriots met again in Super Bowl LII , following the 2017 season ,
with the Eagles taking their revenge 41 -- 33 . This is the last time that a team has won back - to - back Super Bowls , with the Patriots losing their second
playoff game a year later and then , for the next eight years , every team either losing their first playoff game or missing them altogether . The streak was
broken in 2014 when the Seahawks defeated the Panthers and ultimately advanced to the Super Bowl , only to lose to a Patriots goal line stand .
</item 20>
=== END ITEM id=db1730ca18abb3dc ===

=== ITEM id=3a7d9ab4b5bfe2f6 ===
Gold sentences and facts:
Sentence 0: Ash Lieb (born 22 August 1982) is an Australian artist, writer and comedian, known for his surreal humour and art.
  Fact 0.0: Ash Lieb was born on 22 August 1982.
  Fact 0.1: Ash Lieb is an Australian artist.
  Fact 0.2: Ash Lieb is an Australian writer.
  Fact 0.3: Ash Lieb is an Australian comedian.
  Fact 0.4: Ash Lieb is known for his surreal humour.
  Fact 0.5: Ash Lieb is known for his surreal art.
Sentence 1: Helen Elswyth Thane Ricker Beebe (May 16, 1900 – July 31, 1984) was an American romance novelist.
  Fact 1.0: Helen Elswyth Thane Ricker Beebe was born on May 16, 1900.
  Fact 1.1: Helen Elswyth Thane Ricker Beebe died on July 31, 1984.
  Fact 1.2: Helen Elswyth Thane Ricker Beebe was an American romance novelist.

Retrieved items:
<item 1>
Matt Thiessen
Matthew Arnold "Matt" Thiessen (born August 12, 1980) is a Canadian-American musician, singer and songwriter known for being co-founder, lead singer, guitarist,
pianist, and primary songwriter for the Christian rock band Relient K.

 With Relient K, he has released eight full-length albums, including three that were certified Gold, and three that peaked in the top twenty on the "Billboard"
200.

 Outside of his work with Relient K, Thiessen maintains a low-profile side project called Matthew Thiessen and the Earthquakes.

 In 2009, he co-produced and collaborated on Owl City's album "Ocean Eyes".
</item 1>

<item 2>
Dash and Lilly
Dash and Lilly is a 1999 Emmy and Golden Globe Award-nominated biographical television film about writers Dashiell Hammett and Lillian Hellman.

 The film was directed by actress Kathy Bates and written by Jerrold L. Ludwig.

 It stars Sam Shepard and Judy Davis.
</item 2>

<item 3>
Hans Aschenborn
Hans Anton Aschenborn (1 February 1888 – 10 April 1931) was a renowned animal painter of African wildlife.

 He worked both in Germany and in southern Africa.

 His work is featured in the older German Thieme-Becker or Saur art encyclopedia.

 A Master of Arts thesis by Karin Skawran concerning the graphic works of Hans Anton Aschenborn was published in the South African art and culture periodical,
"Lantern" in 1965.)

 In 1963 the University of Pretoria published a book about Aschenborn as an artist entitled, "Hans Anton Aschenborn : Mens en Kunstenaar".

 In 1970 another one followed by the Pretoria Art Museum (South Africa).

 Other publications on Aschenborn feature his etchings and linocuts.
</item 3>

<item 4>
Scott Treleaven
Scott Treleaven is a Canadian artist whose work employs a variety of media including collage, film, video, drawing, photography and installation.
</item 4>

<item 5>
Vladimir Ashkenazy
Vladimir Davidovich Ashkenazy (Russian: Влади́мир Дави́дович Ашкена́зи , "Vladimir Davidovich Ashkenazi"; born 6 July 1937) is an internationally recognized
solo pianist, chamber music performer, and conductor.

 He is originally from Russia and has held Icelandic citizenship since 1972.

 He has lived in Switzerland since 1978.

 Ashkenazy has collaborated with well-known orchestras and soloists.

 In addition, he has recorded a large storehouse of classical and romantic works.

 His recordings have earned him five Grammy awards plus Iceland's Order of the Falcon.
</item 5>

<item 6>
Elswyth Thane
Helen Elswyth Thane Ricker Beebe (May 16, 1900 – July 31, 1984) was an American romance novelist.

 Born in Burlington, Iowa, she was the daughter of a local teacher and high school principal.

 The family moved to New York City in 1918, and "Helen Ricker" changed her name to "Elswyth Thane".

 She began working as a freelance writer in the 20s, and became a newspaper writer and a Hollywood screenwriter.

 Her first novel, "Riders of the Wind", was published in 1926.

 Her novel, "The Tudor Wench", about Elizabeth I of England, was made into a play.

 She was a collector of scarves.
</item 6>

<item 7>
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
</item 7>

<item 8>
Oliver Lieb
Oliver Lieb (born 1969 in Frankfurt, Germany) is a German electronic music producer and DJ.

 Lieb is known to have more than a dozen aliases with over 200 productions and remixes in various electronic genres such as trance, house, and techno.

 He has also produced tracks for other artists.
</item 8>

<item 9>
Kate McTell
Kate McTell (born Ruthy Kate Williams; August 22, 1911 – October 3, 1991) was an American blues musician and nurse from Jefferson County, Georgia.

 She is known primarily as the former wife of the blues musician Blind Willie McTell, whom she accompanied vocally on several recordings.

 She may have recorded as Ruby Glaze, but there is some uncertainty about whether she and Glaze were the same person, despite the fact that she claimed to be
Glaze.
</item 9>

<item 10>
This Mortal Coil
This Mortal Coil was a music collective led by Ivo Watts-Russell, founder of the British record label 4AD.

 Although Watts-Russell and John Fryer were technically the only two official members, the band's recorded output featured a large rotating cast of supporting
artists, many of whom were otherwise associated with 4AD, including members of Cocteau Twins, Colourbox, and Dead Can Dance.

 The project became known for its gothic, dream pop sound, and released three full albums beginning in 1984 with "It'll End in Tears".
</item 10>

<item 11>
Litbits
Litbits is a literary discussion radio programme and podcast, hosted by academic Adam Smyth and literary journalist James Kidd.

 Guests on the programme have included Polly Russell, Paul Myerscough, Alex von Tunzelmann, Samantha Ellis, Jonathan Beckman, Hallie Rubenhold, Steve Rose, Joe
Brooker, Dennis Duncan, Dinah Roe, Giles Milton and Liane Strauss.

 Subjects covered include Rooms and Procrastination.
</item 11>

<item 12>
Between the Lines (Evermore song)
"Between the Lines" is the first single by Evermore, taken from their third studio album "".

 Evermore's Jon Hume said that "Between the Lines was the first song to come out of a search for a new musical experience as a band."

 It was released as a free download on Evermore's official website on 10 November 2008.
</item 12>

<item 13>
Lucille Watahomigie
Thew AILDI was the inspiration for the Canadian Indigenous Languages and Literacy Development Institute (CILLDE) which was formed in 1999.

 She has also taught at the institute since its inception and continues to teach there on a regular basis.

 Some of her other published works include "Spirit Mountain: A Yuman Anthology", of which she was an editor, as well as works on bilingual education,
ethnobotany, education, linguistics and language revitalization.
</item 13>

<item 14>
Ash Lieb
Ash Lieb (born 22 August 1982) is an Australian artist, writer and comedian, known for his surreal humour and art.

 Born in Ballarat, Ash Lieb began exhibiting art at eight years of age, and at the age of fifteen, wrote his first novel, "The Secret Well".

 Throughout his career, Lieb has created a diverse range of artworks, books, short films, and comedic performances, which have often possessed philosophical or
psychiatric undertones.
</item 14>

<item 15>
Onyx (Cornish band)
The Onyx or Onyx is a psychedelic rock band formed in Wadebridge, Cornwall, UK in 1965.

 Out of the ashes of Rick & The Hayseeds the band came to be known as The Onyx Set, named after an Onyx ring owned by original band member Mike Black-Borow.

 After various changes in the line-up they shortened their name to The Onyx and the classic line-up was formed.

 The band members were: guitarist Alan Hodge, who had previously played with various local bands such as The Buccaneers and The Fabulous Jaguars, vocalist Tony
Priest, bassist Dick Bland, keyboard player Steve Cotton and drummer Roger Dell.
</item 15>

<item 16>
Tryst (novel)
Tryst, written in 1939 by Elswyth Thane, is a story of two people and a seemingly ordinary home.

 While a quick summary may make it sound like a Horror novel, it actually borders on Mystery and Romance.
</item 16>

<item 17>
The Preytells
The Preytells were an Australian indie rock band from Perth, formed in 2004 by Jessica Bennett (a.k.a. Audrey Tell) on lead guitar and backing vocals, Simon
Okely (a.k.a. Will Tell) on guitar and lead vocals, Jaclyn Pearson on drums and percussion and Cameron Stewart on bass guitar and backing vocals.

 Their sole album, "Flood Songs/June Songs", was issued in September 2009; before they disbanded later that year.

 Their single, "Shout!"

 ( May 2008), was nominated for WAM Song of the Year in the Pop category in 2008; while, "Lord Hold My Hand", was nominated for the same category in 2009.
</item 17>

<item 18>
Leah Flanagan
Leah Flanagan is a singer-songwriter from Sydney, NSW.

 Leah has appeared on Australian TV shows Spicks & Specks and RockQuiz, has released 2 albums and toured extensively through Australia with her music and part
of festival ensembles.

 Leah’s status as an Indigenous musician is one of pride and respect; she has helped make history with such recent essential albums as Archie Roach’s 25th
anniversary reissue of Charcoal Lane and Buried Country 1.5, The Story of Aboriginal Country Music.

 Her latest album Saudades was recorded at the studio of Midnight Oil's Jim Moginie and mixed by Paul McKercher (You Am I, Augie March)
</item 18>

<item 19>
Richard Hawley
Richard Willis Hawley (born 17 January 1967) is an English guitarist, singer-songwriter and producer.

 After his first band Treebound Story (formed while he was still at school) broke up, Hawley found success as a member of Britpop band Longpigs in the 1990s.

 After that group broke up in 2000, he later joined the band Pulp, led by his friend Jarvis Cocker, for a short time.

 As a solo musician, Hawley has released seven studio albums.

 He has been nominated for a Mercury prize twice and once for a Brit Award.

 He has collaborated with Lisa Marie Presley, Arctic Monkeys, Manic Street Preachers and Paul Weller.
</item 19>

<item 20>
RPA &amp; The United Nations of Sound
RPA & The United Nations of Sound are a British alternative rock band formed by vocalist Richard Ashcroft, former lead singer of The Verve.

 Ashcroft announced the formation of the band (which is a pseudonym more than a real band) and presented the video of the first single, "Are You Ready?"

, on 18 January 2010 in an exclusive premiere on the "NME" website.

 "Are You Ready?"

 was released only in the UK on 1 April 2010 in a limited edition 12" vinyl.

 On 9 April 2010 the band released a fanclub-only track, "Third Eye (Colombus Circle)".

 In the first two weeks of June Ashcroft and his musicians completed a European tour (Ancona, Paris, Berlin, Cologne, Amsterdam, Manchester and London), then
they played in Tokyo and Osaka on 7–8 August 2010 during the Summer Sonic Festival 2010 and also in Melbourne and Sydney respectively on 30 July and 31 July.

 The band played in Australia also during the Splendour in the Grass Festival in late July.
</item 20>
=== END ITEM id=3a7d9ab4b5bfe2f6 ===

=== ITEM id=4561df01c325d939 ===
Gold sentences and facts:
Sentence 0: Yucca is a genus of perennial shrubs and trees in the family Asparagaceae, subfamily Agavoideae.
  Fact 0.0: Yucca is a genus of perennial shrubs and trees.
  Fact 0.1: Yucca is in the family Asparagaceae.
  Fact 0.2: Yucca is in the subfamily Agavoideae.
Sentence 1: Rodgersia is a genus of flowering plants in the Saxifragaceae family.
  Fact 1.0: Rodgersia is a genus of flowering plants.
  Fact 1.1: Rodgersia is in the Saxifragaceae family.
Sentence 2:  "Rodgersia" are herbaceous perennials originating from east Asia.
  Fact 2.0: Rodgersia are herbaceous perennials.
  Fact 2.1: Rodgersia originate from east Asia.

Retrieved items:
<item 1>
Yucca jaliscensis
Yucca jaliscensis is a "Yucca" species native to the highlands of southwestern Mexico.

 Common names for this species include Jalisco Yucca, Jalisco Soapwort, Izote Yucca.

 It is native to mountainous areas at about 5000 feet in the States of Jalisco, Colima and Guanajuato.
</item 1>

<item 2>
Xanthosoma
Xanthosoma is a genus of flowering plants in the arum family, Araceae.

 The genus is native to tropical America but widely cultivated and naturalized in other tropical regions.

 Several are grown for their starchy corms, an important food staple of tropical regions, known variously as "malanga", "otoy", "otoe", cocoyam (or new
cocoyam), "tannia", "tannier", "yautía", "macabo", "ocumo", "macal", "taioba", "dasheen", "quequisque", "ʻ ape" and (in Papua New Guinea) as Singapore taro
("taro kongkong").

 Many other species (including especially "X. roseum") are used as ornamental plants, and in popular horticultural literature are known as ‘ape or elephant ear
(from the purported resemblance of the leaf to an elephant's ear), although the latter name is sometimes also applied to members with similar appearance and
uses in the closely related genera "Caladium", "Colocasia" (i.e., taro), and "Alocasia".
</item 2>

<item 3>
Aspidistra
Aspidistra is a genus of flowering plants in the family Asparagaceae, subfamily Nolinoideae, native to eastern and southeastern Asia, particularly China and
Vietnam.

 They grow in shade under trees and shrubs.

 Their leaves arise more or less directly from ground level, where their flowers also appear.

 The number of species known has increased considerably from the 1980s onwards, with around 100 accepted as of July 2013 . "

Aspidistra elatior" is common worldwide as a foliage house plant that is very tolerant of neglect.

 It and other species can also be grown in shade outside, where they are generally hardy to -5 C .
</item 3>

<item 4>
Alismataceae
The water-plantains (Alismataceae) are a family of flowering plants, comprising 11 genera and between 85 and 95 species.

 The family has a cosmopolitan distribution, with the greatest number of species in temperate regions of the Northern Hemisphere.

 Most of the species are herbaceous aquatic plants growing in marshes and ponds.
</item 4>

<item 5>
Yucca rupicola
Yucca rupicola is a plant in the family Asparagaceae, known as the twistleaf yucca, twisted-leaf yucca, Texas yucca or twisted-leaf Spanish-dagger.

 The species was described by George Heinrich Adolf Scheele in 1850.

 This is a small, acaulescent plant with distinctive twisted leaves.

 It is native to the Edwards Plateau region of Texas and also to northeastern Mexico (Coahuila, Nuevo León).
</item 5>

<item 6>
Yucca brevifolia
Yucca brevifolia is a plant species belonging to the genus "Yucca".

 It is tree-like in habit, which is reflected in its common names: Joshua tree, yucca palm, tree yucca, and palm tree yucca.
</item 6>

<item 7>
Hesperoyucca whipplei
Hesperoyucca whipplei (syn.

 "Yucca whipplei" ) (chaparral yucca, our Lord's candle, Spanish bayonet, Quixote yucca or foothill yucca is a species of flowering plant closely related to,
and formerly usually included in, the genus "Yucca".

 It is native to southern California, United States and Baja California, Mexico, where it occurs mainly in chaparral, coastal sage scrub, and oak woodland plant
communities at altitudes of 0–2500 m.
</item 7>

<item 8>
Yucca
Yucca is a genus of perennial shrubs and trees in the family Asparagaceae, subfamily Agavoideae.

 Its 40-50 species are notable for their rosettes of evergreen, tough, sword-shaped leaves and large terminal panicles of white or whitish flowers.

 They are native to the hot and dry (arid) parts of the Americas and the Caribbean.

 Early reports of the species were confused with the cassava ("Manihot esculenta").

 Consequently, Linnaeus mistakenly derived the generic name from the Taíno word for the latter, "yuca" (spelled with a single "c").

 It is commonly found growing in rural graveyards and when in bloom the cluster of (usually pale) flowers on a thin stalk appear as floating apparitions.
</item 8>

<item 9>
Haemodoraceae
Haemodoraceae is a family of perennial herbaceous flowering plants with 14 genera and 102 known species.

 It is sometimes known as the "bloodwort family".

 Primarily a Southern Hemisphere family, they are found in South Africa, Australia and New Guinea, and in the Americas (from SE U.S.A. to tropical South
America).

 Perhaps the best known are the widely cultivated and unusual kangaroo paws from Australia, of the two closely related genera "Anigozanthos" and "Macropidia".
</item 9>

<item 10>
Aizoaceae
Aizoaceae (the fig-marigold family) is a large family of dicotyledonous flowering plants containing 135 genera and about 1900 species.

 They are commonly known as stone plants or carpet weeds.

 They are often called vygies in South Africa and New Zealand.

 Species that resemble stones or pebbles are sometimes called mesembs.

 Several species are known as ice plants because of the glistening globular bladder cells covering their stems, fruit and leaves, "... they sparkle like ice
crystals."
</item 10>

<item 11>
Cyrtanthus
Cyrtanthus is a genus of perennial, herbaceous and bulbous plants in the family Amaryllidaceae, subfamily Amaryllidoideae.
</item 11>

<item 12>
Yucca aloifolia
Yucca aloifolia is the type species for the genus Yucca.

 Common names include aloe yucca, dagger plant, and Spanish bayonet.

 It grows in sandy soils, especially on sand dunes along the coast.

 "Yucca aloifolia" is native to the Atlantic and Gulf Coasts of the United States from southern Virginia south to Florida and west to the Texas Gulf Coast, to
Mexico along the Yucatán coast, and to Bermuda, and parts of the Caribbean.

 Normally Yucca aloifolia is grown in USDA zones 8 through 11.

 Yucca aloifolia is a popular landscape plant in beach areas along the lower East Coast from Virginia to Florida.
</item 12>

<item 13>
Yucca × schottii
Yucca" × "schottii is a plant species in the genus "Yucca", native to southern Arizona, southwestern New Mexico, and the northern parts of Sonora and Chihuahua.

.

 The common names are Schott's yucca, hoary yucca, and mountain yucca.

 The "×" in the name indicates that this is a nothospecies, regarded as being a natural hybrid between two other species.

 In this case, "Yucca" × "schottii" is believed to have originated as a hybrid between "Y. baccata" and "Y. madrensis".

 "Yucca" × "schottii" is firmly established and does reproduce freely in the wild.
</item 13>

<item 14>
Rodgersia
Rodgersia is a genus of flowering plants in the Saxifragaceae family.

 "Rodgersia" are herbaceous perennials originating from east Asia.
</item 14>

<item 15>
Yucca gloriosa var. tristis
Yucca gloriosa" var.

 "tristis (syn.

 Yucca recurvifolia, "Yucca gloriosa" var.

 "recurvifolia"), known as curve-leaf yucca, curved-leaved Spanish-dagger or pendulous yucca, is a variety of "Yucca gloriosa".

 It is often grown as an ornamental plant, but is native to the southeastern United States.

 In contrast to "Y. gloriosa" var.

 "tristis", the leaves of "Y. gloriosa" var.

 "gloriosa" are hard stiff, erect and narrower.
</item 15>

<item 16>
Bothriochloa ischaemum
Bothriochloa ischaemum is a species of perennial grass in the family Poaceae, found throughout much of the world.

 It is commonly known as yellow bluestem.

 Two varieties are recognized, of which "Bothriochloa ischaemum" var.

 "ischaemum" is native to Europe, Asia, and Africa and naturalized elsewhere, and var.

 "songarica" is native to Asia and naturalized elsewhere.

 Var.

 "songarica" is an invasive weed in Texas, where it is known as "King Ranch bluestem"; it has displaced native grasses in large areas of central and south
Texas.
</item 16>

<item 17>
Caryophyllales
Caryophyllales ( ) is an order of flowering plants that includes the cacti, carnations, amaranths, ice plants, beets, and many carnivorous plants.

 Many members are succulent, having fleshy stems or leaves.
</item 17>

<item 18>
Bognera
Bognera is a monotypic genus of flowering plants in the Araceae family.

 The single species that makes up the genus is Bognera recondita.

 The word "recondita" means "hidden" referring to the fact that the plant is only found in remote areas of Amazonian Brazil near the Peruvian border.

 The species was discovered in the late 1970s and was originally placed in the genus "Ulearum".

 In 1984 a new genus, "Bognera" named after the German Aroid specialist Josef Bogner, was created for it.

 "Bognera" is believed to be closely related to "Dieffenbachia".
</item 18>

<item 19>
Eriogonum heracleoides
Eriogonum heracleoides (common names parsnipflower buckwheat, whorled buckwheat, and Wyeth buckwheat) has many flowering clusters that are cream or off-white in
color.

 Its usual habitat is rocky areas such as sagebrush deserts and Ponderosa pine forests.

 Parsnipflower buckwheat is in the genus "Eriogonum" and the family Polygonaceae which is a family of plants known as the "knotweed family".

 It inhabits much of the western part of the United States.
</item 19>

<item 20>
Yucca glauca
Yucca glauca (syn.

 "Yucca angustifolia") is a species of perennial evergreen plant, adapted to xeric (dry)growth conditions.

 It is also known as small soapweed, soapweed yucca, Spanish bayonet, Great Plains yucca and beargrass.
</item 20>
=== END ITEM id=4561df01c325d939 ===

=== ITEM id=19b75f52490fb326 ===
Gold sentences and facts:
Sentence 0: Pterostyrax, the epaulette tree, is a small genus of four species of deciduous large shrubs or small trees in the family Styracaceae, native to eastern Asia in China and Japan.
  Fact 0.0: Pterostyrax is also called the epaulette tree.
  Fact 0.1: Pterostyrax is a small genus.
  Fact 0.2: Pterostyrax has four species.
  Fact 0.3: Pterostyrax species are deciduous.
  Fact 0.4: Pterostyrax species are large shrubs or small trees.
  Fact 0.5: Pterostyrax is in the family Styracaceae.
  Fact 0.6: Pterostyrax is native to eastern Asia.
  Fact 0.7: Pterostyrax is native to China.
  Fact 0.8: Pterostyrax is native to Japan.
Sentence 1: Dregea is a genus of vines in the Apocynaceae, first described as a genus with this name in 1838.
  Fact 1.0: Dregea is a genus of vines.
  Fact 1.1: Dregea is in the family Apocynaceae.
  Fact 1.2: Dregea was first described as a genus with this name in 1838.
Sentence 2:  It is native to Africa and southern Asia.
  Fact 2.0: Dregea is native to Africa.
  Fact 2.1: Dregea is native to southern Asia.

Retrieved items:
<item 1>
Rhabdodontidae
Ősi "et al." (2012) proposed that "Rhabdodon" underwent gigantism on the mainland, as opposed to "Zalmoxes" and "Mochlodon" experiencing nanism on island
habitats.

 In 2013, Darren Naish discovered a tiny rhabdodont tibia from Sebeș, Romania, turning out to be the smallest known; a paper (Brusette et "al" 2013.)

 later in the same year identified it as "Zalmoxes", cf. "Z. shqiperorum".
</item 1>

<item 2>
Dregea
Dregea is a genus of vines in the Apocynaceae, first described as a genus with this name in 1838.

 It is native to Africa and southern Asia.
</item 2>

<item 3>
Styrax vilcabambae
Styrax vilcabambae (syn.

 "Pamphilia vilcabambae" D.R.Simpson) is a species of flowering plant in the genus "Styrax" and the family Styracaceae.

 It is endemic to Peru.
</item 3>

<item 4>
Lithocarpus
Lithocarpus is a genus in the beech family Fagaceae, differing from "Quercus" in the erect spikes of insect-pollinated male flowers and the short styles with
punctate stigmas on the female flowers.

 The World Checklist (see link below) accepts 334 species, though some other texts suggest as few as 100 species.

 About 100 Asian species of the genus were formerly treated in the genus "Pasania".

 All are native to east and southeast Asia.

 These Asian species do not have a well-known English vernacular name, though the generic term stone oak has been proposed.
</item 4>

<item 5>
Styrax fraserensis
Styrax fraserensis is a species of flowering plant in the genus "Styrax" and family Styracaceae.

 It is a tree endemic to Peninsular Malaysia.

 It is threatened by habitat loss.
</item 5>

<item 6>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 6>

<item 7>
Pterostyrax
Pterostyrax, the epaulette tree, is a small genus of four species of deciduous large shrubs or small trees in the family Styracaceae, native to eastern Asia in
China and Japan.

 They grow 4 - tall, with alternate, simple ovate leaves 6 - long and 4 - broad.

 The flowers are white, produced in dense panicles 8 - long.

 The fruit is an oblong dry drupe, with longitudinal ribs or narrow wings (the wings are absent in the related genus "Styrax", whence the name "Pterostyrax",
"winged styrax").
</item 7>

<item 8>
Dregea volubilis
Dregea volubilis is a species of plant in the Apocynaceae family that is native to India.
</item 8>

<item 9>
Rhabdodontidae
Rhabdodontids were herbivorous ornithopod dinosaurs from the Cretaceous Period.

 Rhabdodontids were similar to large, robust "hypsilophodonts", with deep skulls and jaws.

 The family was first proposed by David B. Weishampel and colleagues in 2002.

 The rhabdodontids were defined as "the most recent common ancestor of "Zalmoxes robustus" and "Rhabdodon priscus" and all the descendants of this common
ancestor".

 In 2005, Paul Sereno defined the family as "the most inclusive clade containing "Rhabdodon priscus" but not "Parasaurolophus walkeri"".

 The Rhabdodontidae includes the type genus "Rhabdodon", "Zalmoxes", "Mochlodon" and possibly "Muttaburrasaurus".

 Rhabdodontid fossils have been found in Europe and Australia in formations dating from the Early to Late Cretaceous, 100 to 66 million years ago.

 Ősi "et al."
</item 9>

<item 10>
Dregea sinensis
Dregea sinensis is a species of plant in the Apocynaceae family that is native to China.
</item 10>

<item 11>
Styrax crotonoides
Styrax crotonoides is a species of plant in the genus "Styrax" and family Styracaceae.

 It is found in Peninsular Malaysia and Singapore.
</item 11>

<item 12>
Leycesteria
Leycesteria is a genus of flowering plants in the honeysuckle family Caprifoliaceae, native to temperate Asia in the Himalaya and southwestern China.
</item 12>

<item 13>
Pterostyrax hispidus
Pterostyrax hispidus, the epaulette tree or fragrant epaulette tree, is a species of flowering plant in the family Styracaceae, native to China and Japan.

 Growing to 15 m tall by 12 m broad, it is a substantial, spreading, deciduous shrub with oval leaves up to 20 cm long, and clusters of pure white, fragrant,
pendent flowers in summer.
</item 13>

<item 14>
Tricyrtis
Tricyrtis is a genus of Asian flowering plants in the lily family, with approximately 20 known species.

 The species are commonly known in English as toad lilies.

 The genus has a native range from the Himalayas to eastern Asia, including China, Japan, Philippines and Taiwan, and a few species are cultivated for their
ornamental qualities in other parts of the world.
</item 14>

<item 15>
Styrax
Storax or snowbell is the common names of Styrax, a genus of about 130 species of large shrubs or small trees in the family Styracaceae, mostly native to warm
temperate to tropical regions of the Northern Hemisphere, with the majority in eastern and southeastern Asia, but also crossing the equator in South America.

 The resin obtained from the tree is called storax or benzoin (not to be confused with the "Liquidambar" storax balsam).
</item 15>

<item 16>
Styrax litseoides
Styrax litseoides is a species of flowering plant in the genus "Styrax" and family Styracaceae.

 It is endemic to Vietnam.
</item 16>

<item 17>
Strobilanthes
Strobilanthes is a genus of about 350 species of flowering plants in the family Acanthaceae, mostly native to tropical Asia and Madagascar, but with a few
species extending north into temperate regions of Asia.

 Many species are cultivated for their 2-lipped, hooded flowers in shades of blue, pink, white and purple.

 Most are frost-tender and require protection in frost-prone areas.
</item 17>

<item 18>
Lepidozamia
Lepidozamia is a genus of two species of cycad, both endemic to Australia.

 The name, derived from the Greek word lepidos, meaning scaly, refers to the scale-like structure of the stem and leaf bases.

 They are native to rainforest climates in eastern Queensland and eastern New South Wales.

 They have a chromosome number of 2n = 18.
</item 18>

<item 19>
Hydrangea
Hydrangea ( ; common names hydrangea or hortensia) is a genus of 70–75 species of flowering plants native to southern and eastern Asia (China, Japan, Korea, the
Himalayas, and Indonesia) and the Americas.

 By far the greatest species diversity is in eastern Asia, notably China, Japan, and Korea.

 Most are shrubs 1 to 3 meters tall, but some are small trees, and others lianas reaching up to 30 m by climbing up trees.

 They can be either deciduous or evergreen, though the widely cultivated temperate species are all deciduous.
</item 19>

<item 20>
Aspidistra
Aspidistra is a genus of flowering plants in the family Asparagaceae, subfamily Nolinoideae, native to eastern and southeastern Asia, particularly China and
Vietnam.

 They grow in shade under trees and shrubs.

 Their leaves arise more or less directly from ground level, where their flowers also appear.

 The number of species known has increased considerably from the 1980s onwards, with around 100 accepted as of July 2013 . "

Aspidistra elatior" is common worldwide as a foliage house plant that is very tolerant of neglect.

 It and other species can also be grown in shade outside, where they are generally hardy to -5 C .
</item 20>
=== END ITEM id=19b75f52490fb326 ===

=== ITEM id=ea4b5e68bcf2cdc5 ===
Gold sentences and facts:
Sentence 0: The original start date was January 2002 , but was pushed to February 7 in Los Angeles , California . Locations included Burbank , Downey , New York City , LA / Ontario International Airport ( which doubled for Miami International Airport ) , Quebec City and Montreal . The film was shot in 147 locations in only 52 days . DiCaprio reflected , `` Scenes that we thought would take three days took an afternoon '' . Filming ran from April 25 -- 30 in Park Avenue , just outside the Waldorf - Astoria Hotel . Production moved to Orange , New Jersey and returned to Brooklyn for bank and courthouse scenes . Shooting also took place at the TWA Flight Center at John F. Kennedy International Airport . Quebec City was chosen for its European character and French feel . Place Royale , within Old Quebec , stands for Montrichard -- the church in the background of the arrest scene is Notre - Dame - des - Victoires . Filming ended on May 12 in Montreal .
  Fact 0.0: The original start date was January 2002.
  Fact 0.1: The start date was pushed to February 7 in Los Angeles, California.
  Fact 0.2: Locations included Burbank.
  Fact 0.3: Locations included Downey.
  Fact 0.4: Locations included New York City.
  Fact 0.5: Locations included LA / Ontario International Airport.
  Fact 0.6: LA / Ontario International Airport doubled for Miami International Airport.
  Fact 0.7: Locations included Quebec City.
  Fact 0.8: Locations included Montreal.
  Fact 0.9: The film was shot in 147 locations.
  Fact 0.10: The film was shot in only 52 days.
  Fact 0.11: DiCaprio reflected that scenes thought to take three days took an afternoon.
  Fact 0.12: Filming ran from April 25 to 30 in Park Avenue.
  Fact 0.13: Park Avenue filming was just outside the Waldorf-Astoria Hotel.
  Fact 0.14: Production moved to Orange, New Jersey.
  Fact 0.15: Production returned to Brooklyn for bank and courthouse scenes.
  Fact 0.16: Shooting also took place at the TWA Flight Center at John F. Kennedy International Airport.
  Fact 0.17: Quebec City was chosen for its European character.
  Fact 0.18: Quebec City was chosen for its French feel.
  Fact 0.19: Place Royale, within Old Quebec, stands for Montrichard.
  Fact 0.20: The church in the background of the arrest scene is Notre-Dame-des-Victoires.
  Fact 0.21: Filming ended on May 12 in Montreal.
Sentence 1: Catch Me If You Can is a 2002 American biographical crime film directed and co-produced by Steven Spielberg from a screenplay by Jeff Nathanson . The film is based on the life of Frank Abagnale , who , before his 19th birthday , successfully performed cons worth millions of dollars by posing as a Pan American World Airways pilot , a Georgia doctor and a Louisiana parish prosecutor . His primary crime was check fraud ; he became so experienced that the FBI eventually turned to him for help in catching other checking forgers . The film stars Leonardo DiCaprio and Tom Hanks , with Christopher Walken , Martin Sheen , and Nathalie Baye in supporting roles .
  Fact 1.0: Catch Me If You Can is a 2002 American biographical crime film.
  Fact 1.1: Catch Me If You Can was directed by Steven Spielberg.
  Fact 1.2: Catch Me If You Can was co-produced by Steven Spielberg.
  Fact 1.3: Catch Me If You Can has a screenplay by Jeff Nathanson.
  Fact 1.4: The film is based on the life of Frank Abagnale.
  Fact 1.5: Frank Abagnale successfully performed cons worth millions of dollars before his 19th birthday.
  Fact 1.6: Frank Abagnale performed cons by posing as a Pan American World Airways pilot.
  Fact 1.7: Frank Abagnale performed cons by posing as a Georgia doctor.
  Fact 1.8: Frank Abagnale performed cons by posing as a Louisiana parish prosecutor.
  Fact 1.9: Abagnale's primary crime was check fraud.
  Fact 1.10: Abagnale became so experienced that the FBI eventually turned to him for help.
  Fact 1.11: The FBI turned to Abagnale for help in catching other checking forgers.
  Fact 1.12: The film stars Leonardo DiCaprio.
  Fact 1.13: The film stars Tom Hanks.
  Fact 1.14: Christopher Walken, Martin Sheen, and Nathalie Baye have supporting roles in the film.
Sentence 2: Development for the film started in 1980 , but did not progress until 1997 , when the film rights to Abagnale 's book were sold to Spielberg 's DreamWorks . David Fincher , Gore Verbinski , Lasse Hallström , Miloš Forman , and Cameron Crowe had all been possible candidates for director before Spielberg decided to direct . Filming took place from February to May 2002 . The film was a financial and critical success , and was received positively by both critics and Abagnale .
  Fact 2.0: Development for the film started in 1980.
  Fact 2.1: Development did not progress until 1997.
  Fact 2.2: In 1997, the film rights to Abagnale's book were sold to Spielberg's DreamWorks.
  Fact 2.3: David Fincher was a possible candidate for director before Spielberg decided to direct.
  Fact 2.4: Gore Verbinski was a possible candidate for director before Spielberg decided to direct.
  Fact 2.5: Lasse Hallström was a possible candidate for director before Spielberg decided to direct.
  Fact 2.6: Miloš Forman was a possible candidate for director before Spielberg decided to direct.
  Fact 2.7: Cameron Crowe was a possible candidate for director before Spielberg decided to direct.
  Fact 2.8: Filming took place from February to May 2002.
  Fact 2.9: The film was a financial success.
  Fact 2.10: The film was a critical success.
  Fact 2.11: The film was received positively by both critics and Abagnale.

Retrieved items:
<item 1>
Catch Me If You Can
Contents ( hide ) 1 Plot 2 Cast 3 Production 3.1 Development 3.2 Casting 3.3 Filming 4 Music 5 Historical accuracy 6 Themes 7 Release 7.1 Box office 7.2
Critical response 7.3 Home media 8 Musical adaptation 9 See also 10 References 11 External links Plot ( edit ) In 1963 , teenaged Frank Abagnale lives in New
Rochelle , New York with his father Frank Abagnale , Sr. , and French mother Paula . When Frank Sr. is denied a business loan at Chase Manhattan Bank due to
unknown difficulties with the IRS , the family is forced to move from their large home to a small apartment . Paula carries on an affair with Jack , a friend of
her husband . Meanwhile , Frank poses as a substitute teacher in his French class . Frank 's parents file for divorce , and Frank runs away . When he runs out
of money , he begins relying on confidence scams to get by . Soon , Frank 's cons increase and he even impersonates an airline pilot .
</item 1>

<item 2>
Catch Me If You Can
Catch Me If You Can - wikipedia Catch Me If You Can Jump to : navigation , search This article is about the 2002 film . For other uses , see Catch Me If You Can
( disambiguation ) . Catch Me If You Can Theatrical release poster Directed by Steven Spielberg Produced by Steven Spielberg Walter F. Parkes Screenplay by Jeff
Nathanson Based on Catch Me If You Can by Frank Abagnale and Stan Redding Starring Leonardo DiCaprio Tom Hanks Music by John Williams Cinematography Janusz
Kamiński Edited by Michael Kahn Production company Amblin Entertainment Parkes / MacDonald Productions Distributed by DreamWorks Pictures Release date December
25 , 2002 ( 2002 - 12 - 25 ) Running time 141 minutes Country United States Language English Budget $52 million Box office $352.1 million Catch Me If You Can is
a 2002 American biographical crime film directed and co-produced by Steven Spielberg from a screenplay by Jeff Nathanson .
</item 2>

<item 3>
Catch Me If You Can
During this negotiation period , Spielberg began to consider directing the film himself , eventually dropping projects such as Big Fish and Memoirs of a Geisha
. Spielberg officially committed to directing in August 2001 . The search for Strong 's portrayer lasted months but Amy Adams was eventually cast . Spielberg ``
loved '' her tape and producer Walter F. Parkes commented that she was `` as fresh and honest as anyone we 'd seen , '' which was an important element in the
role . Christopher Walken was cast as Frank Abagnale , Sr. following Parkes ' suggestion . Martin Sheen played Roger Strong as he had `` intimidating presence
'' . Spielberg wanted a French actress to portray Paula Abagnale to stay true to the facts . He asked for the help of Brian De Palma , who was living in Paris
and he did tests with several actresses such as Nathalie Baye . Spielberg had seen Jennifer Garner on Alias and wanted her to play a small role in the film due
to her busy schedule . Filming ( edit ) The original start date was January 2002 , but was pushed to February 7 in Los Angeles , California .
</item 3>

<item 4>
Catch Me If You Can
Frank Abagnale , Jr. and Stan Redding . Catch Me If You Can : The Amazing True Story of the Youngest and Most Daring Con Man in the History of Fun and Profit .
( ISBN 0 - 06 - 052971 - 7 ) . External links ( edit ) Wikiquote has quotations related to : Catch Me If You Can Catch Me If You Can on IMDb Catch Me If You Can
at AllMovie Catch Me If You Can at the TCM Movie Database Catch Me If You Can at the American Film Institute Catalog Catch Me If You Can at Box Office Mojo
Catch Me If You Can at Rotten Tomatoes Catch Me If You Can at Metacritic An Interview with Leonardo DiCaprio - Movies Feature at IGN Official website for Catch
Me If You Can the musical ( hide ) Steven Spielberg Filmography Awards and nominations Films directed Firelight ( 1964 ) Slipstream ( 1967 ) Amblin ' ( 1968 )
Night Gallery ( `` Eyes '' segment , 1969 ) L.A.
</item 4>

<item 5>
Catch Me If You Can
James Berardinelli observed , `` Catch Me if You Can never takes itself or its subjects too seriously , and contains more genuinely funny material than about 90
% of the so - called ' comedies ' found in multiplexes these days '' . In addition Berardinelli praised John Williams ' film score , which he felt was `` more
intimate and jazzy than his usual material , evoking ( intentionally ) Henry Mancini '' . Peter Travers was one of few who gave the film a negative review .
Travers considered Catch Me if You Can to be `` bogged down over 140 minutes . A film that took off like a hare on speed ends like a winded tortoise . '' At the
75th Academy Awards , Christopher Walken and John Williams were nominated for Best Supporting Actor and Best Original Score . Walken won the same category at
the 56th British Academy Film Awards , while Williams , costume designer Mary Zophres and screenwriter Jeff Nathanson received nominations . DiCaprio was
nominated for the Golden Globe Award for Best Actor in a Motion Picture -- Drama . Williams also earned a Grammy Award nomination .
</item 5>

<item 6>
Catch Me If You Can
British Board of Film Classification . December 13 , 2002 . Retrieved February 13 , 2016 . Jump up ^ Van Luling , Todd ( October 17 , 2014 ) . `` 11 Easter Eggs
You Never Noticed In Your Favorite Movies '' . The Huffington Post . TheHuffingtonPost.com , Inc . Retrieved January 29 , 2015 . ^ Jump up to : Frank Abagnale (
September 3 , 2002 ) . `` Comments '' . Abagnale & Associates . Archived from the original on February 16 , 2009 . Retrieved June 30 , 2008 . ^ Jump up to :
Claude Brodesser ; Dana Harris ( August 21 , 2001 ) . `` D'Works to play ' Catch ' '' . Variety . Retrieved June 30 , 2008 . Jump up ^ Charles Lyons ; Dade
Hayes ( January 8 , 2002 ) . `` D'Works sets play date for pricey ' Catch ' '' . Variety . Retrieved June 29 , 2008 .
</item 6>

<item 7>
Catch Me If You Can
Williams also earned a Grammy Award nomination . Elements of the film were later parodied in The Simpsons episode `` Catch ' Em If You Can '' . Home media (
edit ) Catch Me If You Can was released on DVD on May 6 , 2003 and on Blu - ray on December 4 , 2012 . Musical adaptation ( edit ) Main article : Catch Me If
You Can ( musical ) A musical adaptation of the same name premiered at the 5th Avenue Theatre in Seattle , Washington in July 2009 , starring Aaron Tveit and
Norbert Leo Butz . It began previews on Broadway at the Neil Simon Theatre on March 11 , 2011 and officially opened April 10 , 2011 . The musical was nominated
for four Tony Awards , including Best Musical . See also ( edit ) The Great Impostor , a 1961 film based on the story of an impostor named Ferdinand Waldo
Demara . The Pretender , a TV series References ( edit ) Jump up ^ `` CATCH ME IF YOU CAN ( 12A ) '' . British Board of Film Classification . December 13 , 2002
.
</item 7>

<item 8>
Catch Me If You Can
However , Abagnale praised the idea . `` Even though I did n't see my dad again , every night after living a brilliant day and meeting many women , and making
much money , I 'd come back alone to a hotel room and I would just think of my mom and dad and fantasize about getting them back together again , and cry . It
's the justification of a fantasy . '' In the shooting script the character was referred to as Joseph Shea , but was changed to Carl Hanratty for unknown
reasons . Themes ( edit ) Catch Me if You Can deals with themes of broken homes and troubled childhoods . Spielberg 's parents divorced when he was a teenager ,
similar to Frank Abagnale 's situation . In the film , Carl Hanratty is also divorced from his wife , who lives with their daughter in Chicago . `` Some of my
films have had to do with broken homes and people on the run from their sad pasts '' , Spielberg stated . `` But there are those strands that got me to say :
you know , there 's something also about me that I can say through the telling of this kind of lighthearted story '' .
</item 8>

<item 9>
Catch Me If You Can
The film is based on the life of Frank Abagnale , who , before his 19th birthday , successfully performed cons worth millions of dollars by posing as a Pan
American World Airways pilot , a Georgia doctor and a Louisiana parish prosecutor . His primary crime was check fraud ; he became so experienced that the FBI
eventually turned to him for help in catching other checking forgers . The film stars Leonardo DiCaprio and Tom Hanks , with Christopher Walken , Martin Sheen ,
and Nathalie Baye in supporting roles . Development for the film started in 1980 , but did not progress until 1997 , when the film rights to Abagnale 's book
were sold to Spielberg 's DreamWorks . David Fincher , Gore Verbinski , Lasse Hallström , Miloš Forman , and Cameron Crowe had all been possible candidates for
director before Spielberg decided to direct . Filming took place from February to May 2002 . The film was a financial and critical success , and was received
positively by both critics and Abagnale .
</item 9>

<item 10>
Catch Me If You Can
The marketing department was careful to market the film as `` inspired by a true story '' in order to avoid controversy similar to that surrounding A Beautiful
Mind ( 2001 ) and The Hurricane ( 1999 ) , both of which deviated from history . The premiere took place at Westwood , Los Angeles , California on December 18 ,
2002 . Box Office ( edit ) Catch Me If You Can was released on December 25 , 2002 , earning slightly above $30 million in 3,225 theaters during its opening
weekend . The film went on to gross $164.6 million in North America and $187.5 million in foreign countries , coming at a worldwide total of $352.1 million .
The film was a financial success , recouping the $52 million budget six times over . Catch Me If You Can was the eleventh highest - grossing film of 2002 .
Minority Report ( also directed by Spielberg ) was tenth highest . Critical response ( edit ) On Rotten Tomatoes , the film has a certified fresh rating of 96 %
, based on 197 reviews , with an average rating of 7.9 / 10 .
</item 10>

<item 11>
Catch Me If You Can
Jump up ^ Brian Linder ( May 2 , 2002 ) . `` Spielly Update : ' Report ' , ' Catch Me ' '' . IGN . Retrieved July 1 , 2008 . Jump up ^ Army Archerd ( May 14 ,
2002 ) . `` ' Sierra Madre ' inspires ' Spider - Man ' helmer '' . Variety . Retrieved July 1 , 2008 . ^ Jump up to : Stax ( November 15 , 2001 ) . `` The Man
Behind ' Catch Me If You Can ' '' . IGN . Retrieved July 1 , 2008 . ^ Jump up to : Steve Head ( December 17 , 2002 ) . `` An Interview with Steven Spielberg ''
. IGN . Retrieved June 30 , 2008 . Jump up ^ Claude Brodesser ( August 28 , 2001 ) . `` D'Works tracking top cop for Catch '' . Variety . Retrieved June 30 ,
2008 . Jump up ^ Josef Adalian ( December 10 , 2002 ) .
</item 11>

<item 12>
Catch Me If You Can
By April 2000 , David Fincher was attached to direct over the course of a few months , but dropped out in favor of Panic Room . In July 2000 , Leonardo DiCaprio
had entered discussions to star , with Gore Verbinski to direct . Steven Spielberg signed on as producer , and filming was set to begin in March 2001 . Casting
( edit ) Verbinski cast James Gandolfini as Carl Hanratty , Ed Harris as Frank Abagnale , Sr. , and Chloë Sevigny as Brenda Strong . Verbinski dropped out
because of DiCaprio 's commitment on Gangs of New York . Lasse Hallström was in negotiations to direct by May 2001 , but dropped out in July 2001 . At this
stage Harris and Sevigny left the film , but Gandolfini was still attached . Spielberg , co-founder of DreamWorks , offered the job of director to Miloš Forman
, and considered hiring Cameron Crowe .
</item 12>

<item 13>
Catch Me If You Can
Jump up ^ Mick LaSalle ( December 25 , 2002 ) . `` Holiday Movies '' . San Francisco Chronicle . Retrieved July 3 , 2008 . Jump up ^ Stephen Hunter ( December
25 , 2002 ) . `` A Merry Chase '' . The Washington Post . Retrieved July 3 , 2008 . Jump up ^ Berardinelli , James . `` Catch Me If You Can '' . ReelViews.net .
Retrieved July 3 , 2008 . Jump up ^ Travers , Peter ( January 2 , 2003 ) . `` Catch Me If You Can '' . Rolling Stone . Archived from the original on April 19 ,
2008 . Retrieved July 3 , 2008 . Jump up ^ `` 74th Academy Awards '' . Internet Movie Database . Retrieved July 3 , 2008 . Jump up ^ `` 56th BAFTA Awards '' .
Internet Movie Database . Retrieved July 3 , 2008 . Jump up ^ `` Golden Globes : 2003 '' . Internet Movie Database .
</item 13>

<item 14>
Catch Me If You Can
Spielberg also wanted to create a film that sympathized with a crook . He explained , `` Frank was a 21st century genius working within the innocence of the mid
' 60s , when people were more trusting than they are now . I do n't think this is the kind of movie where somebody could say , ' I have a career plan . ' ''
Release ( edit ) `` I know that Hollywood has made a number of changes to the story , but I am honored that Steven Spielberg , Leonardo DiCaprio and Tom Hanks
participated in the making of the movie inspired by my life . It is important to understand that it is just a movie , not a biographical documentary . '' --
Frank Abagnale 's reaction to the film Game Show Network aired the 1977 episode of the television game show To Tell the Truth that featured Frank Abagnale .
Segments were shown on December 29 , 2002 and January 1 , 2003 as promotion .
</item 14>

<item 15>
Catch Me If You Can
Jump up ^ Josef Adalian ( December 10 , 2002 ) . `` Inside Move : Net game for movie link '' . Variety . Retrieved June 30 , 2008 . Jump up ^ `` H'w 'd plays '
Catch ' '' . Variety . December 18 , 2002 . Retrieved June 30 , 2008 . Jump up ^ `` Catch Me If You Can ( 2002 ) '' . Box Office Mojo . Internet Movie Database
. Retrieved June 29 , 2008 . Jump up ^ `` 2002 Yearly Box Office Results '' . Box Office Mojo . Internet Movie Database . Retrieved June 29 , 2008 . Jump up ^
`` Catch Me If You Can '' . Rotten Tomatoes . Flixter . Retrieved June 29 , 2008 . Jump up ^ Ebert , Roger . `` Catch Me If You Can '' . Chicago Sun - Times .
Retrieved July 3 , 2008 . Jump up ^ Mick LaSalle ( December 25 , 2002 ) .
</item 15>

<item 16>
Catch Me If You Can
`` IEG , DiCaprio ' Gang ' up '' . Variety . Retrieved June 30 , 2008 . Jump up ^ `` Catch Me If You Can : Production Notes '' . Culture.com . Retrieved January
8 , 2013 . Jump up ^ Army Archerd ( February 11 , 2002 ) . `` Kudos to Opening Ceremonies '' . Variety . Retrieved June 30 , 2008 . Jump up ^ Army Archerd (
April 2 , 2002 ) . `` ' Tonight Show ' employees get anni bonus '' . Variety . Retrieved June 30 , 2008 . Jump up ^ `` Catch Me If You Can '' . Extra . December
12 , 2002 . Retrieved July 3 , 2008 . Jump up ^ Army Archerd ( April 30 , 2002 ) . `` Who will fill Frank Sinatra 's shoes ? '' . Variety . Retrieved July 1 ,
2008 . Jump up ^ Brian Linder ( May 2 , 2002 ) .
</item 16>

<item 17>
Catch Me If You Can
Locations included Burbank , Downey , New York City , LA / Ontario International Airport ( which doubled for Miami International Airport ) , Quebec City and
Montreal . The film was shot in 147 locations in only 52 days . DiCaprio reflected , `` Scenes that we thought would take three days took an afternoon '' .
Filming ran from April 25 -- 30 in Park Avenue , just outside the Waldorf - Astoria Hotel . Production moved to Orange , New Jersey and returned to Brooklyn for
bank and courthouse scenes . Shooting also took place at the TWA Flight Center at John F. Kennedy International Airport . Quebec City was chosen for its
European character and French feel . Place Royale , within Old Quebec , stands for Montrichard -- the church in the background of the arrest scene is Notre -
Dame - des - Victoires . Filming ended on May 12 in Montreal . Music ( edit ) Main article : Catch Me If You Can ( soundtrack ) The film 's soundtrack was
released on December 10 , 2002 by DreamWorks Records . The original score was composed and conducted by John Williams .
</item 17>

<item 18>
Catch Me If You Can
Broadway - Aimed `` Catch Me If You Can Ends Seattle Premiere Run Aug. 16 '' Archived August 19 , 2009 , at the Wayback Machine ... Playbill . August 16 , 2009
. Retrieved 2011 - 11 - 17 . Jump up ^ `` CATCH ME IF YOU CAN to Open on Broadway April 10 ; Previews March 7 , 2011 '' . BroadwayWorld.com . Retrieved October
17 , 2011 . Jump up ^ `` Catch Me If You Can Books Broadway 's Neil Simon Theatre '' Archived September 26 , 2013 , at the Wayback Machine ... Playbill .
Retrieved October 17 , 2011 . Jump up ^ `` 2011 Tony Nominations Announced ; Book of Mormon Earns 14 Nominations '' Archived September 14 , 2011 , at the
Wayback Machine ... Playbill . Retrieved October 17 , 2011 . Frank Abagnale , Jr. and Stan Redding .
</item 18>

<item 19>
Catch Me If You Can
Jump up ^ `` Golden Globes : 2003 '' . Internet Movie Database . Retrieved July 3 , 2008 . Jump up ^ `` Grammy Awards : 2003 '' . Internet Movie Database .
Retrieved July 3 , 2008 . Jump up ^ Matthew Nastuk , Ian Maxtone - Graham ( 2004 - 04 - 25 ) . `` Catch ' Em if You Can '' . The Simpsons . Season 15 . Episode
331 . Fox Broadcasting Company . Jump up ^ `` Catch Me If You Can -- Box Office Data , DVD Sales , Movie News , Cast Information '' . The Numbers . Retrieved
January 8 , 2013 . Jump up ^ Perkis , Ed ( December 4 , 2012 ) . `` Catch Me If You Can ( Blu - ray ) DVD Review '' . CinemaBlend.com . Retrieved January 8 ,
2013 . Jump up ^ Hetrick , Adam . Broadway - Aimed `` Catch Me If You Can Ends Seattle Premiere Run Aug.
</item 19>

<item 20>
Catch Me If You Can
wikipedia.org/w/index.php?title=Catch_Me_If_You_Can&oldid=821436887 '' Categories : 2002 films English - language films 2000s biographical films 2000s crime
drama films Amblin Entertainment films American biographical films American chase films American crime drama films American films Biographical films about
fraudsters Crime films based on actual events Drama films based on actual events DreamWorks Pictures films Films scored by John Williams Films about con artists
Films about identity theft Films based on biographies Films directed by Steven Spielberg Films set in Atlanta Films set in California Films set in Florida Films
set in France Films set in Louisiana Films set in Westchester County , New York Films set in New York City Films set in the 1960s Films shot in California Films
shot in Montreal Films produced by Steven Spielberg True crime films Fraud in fiction Hidden categories : Webarchive template wayback links Use mdy dates from
October 2015 Good articles Wikipedia articles with GND identifiers Talk Contents About Wikipedia Wikiquote বাংলা Български Català Čeština Dansk Deutsch Español
Euskara فارسی Français Galego 한국어
</item 20>
=== END ITEM id=ea4b5e68bcf2cdc5 ===
