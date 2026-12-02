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

=== ITEM id=57eab655fb5b739c ===
Gold sentences and facts:
Sentence 0: The Sports Museum (also known as The Sports Museum of New England) is a non-profit museum currently located in the TD Garden in Boston, Massachusetts.
  Fact 0.0: The Sports Museum is also known as The Sports Museum of New England.
  Fact 0.1: The Sports Museum is a non-profit museum.
  Fact 0.2: The Sports Museum is currently located in the TD Garden.
  Fact 0.3: The TD Garden is in Boston, Massachusetts.
Sentence 1: TD Garden, often called Boston Garden and "The Garden", is a multi-purpose arena in Boston, Massachusetts.
  Fact 1.0: TD Garden is often called Boston Garden.
  Fact 1.1: TD Garden is often called "The Garden".
  Fact 1.2: TD Garden is a multi-purpose arena.
  Fact 1.3: TD Garden is in Boston, Massachusetts.
Sentence 2:  It opened in 1995 as a replacement for the original Boston Garden and has been known as Shawmut Center, FleetCenter, and TD Banknorth Garden.
  Fact 2.0: TD Garden opened in 1995.
  Fact 2.1: TD Garden opened as a replacement for the original Boston Garden.
  Fact 2.2: TD Garden has been known as Shawmut Center.
  Fact 2.3: TD Garden has been known as FleetCenter.
  Fact 2.4: TD Garden has been known as TD Banknorth Garden.

Retrieved items:
<item 1>
Basketball at the 2015 Pacific Games
Basketball at the 2015 Pacific Games in Port Moresby, Papua New Guinea was held at the BSP Arena and PNG Power Dome on 3–12 July 2015.
</item 1>

<item 2>
Smith Fieldhouse
The George Albert Smith Fieldhouse is a 5,000 seat multi-purpose arena in Provo, Utah.

 Built in 1951, it is the home of the Brigham Young University Cougars volleyball teams and most home gymnastics meets.

 It was named for George Albert Smith, the eighth president of The Church of Jesus Christ of Latter-day Saints, who died the year the fieldhouse opened.

 Prior to the Marriott Center opening in 1971 it was home to the basketball teams.

 At that time, the arena held 10,500 people.

 Smith Fieldhouse also has a track and several offices used by BYU's athletic department.
</item 2>

<item 3>
TD Garden
TD Garden, often called Boston Garden and "The Garden", is a multi-purpose arena in Boston, Massachusetts.

 It is named after its sponsor, TD Bank, a subsidiary of Canada's Toronto-Dominion Bank.

 It opened in 1995 as a replacement for the original Boston Garden and has been known as Shawmut Center, FleetCenter, and TD Banknorth Garden.

 The arena is located directly above the MBTA's North Station.
</item 3>

<item 4>
Alutiiq Museum
This cultural center features a gallery, storage for more than 190,000 local artifacts, including faunal materials, ethnobotanical samples, sediment samples,
field notes, photographs, and maps and a research laboratory.

 The Alutiiq Museum is a small repository, but we care for a very large collection with nearly 250,000 items.

 As a newly founded institution, the Alutiiq Museum sought to develop its policies and practices in professional ways.

 The Alutiiq Museum also uses its collections for community-building among the Alutiiq.

 The Alutiiq Museum is supported and governed by the Alutiiq Heritage Foundation and is dedicated to preserving and sharing Alutiiq heritage.
</item 4>

<item 5>
Alutiiq Museum
The Alutiiq Museum or Alutiiq Museum and Archaeological Repository is a non-profit museum and cultural center dedicated to preserving and sharing the cultural
traditions of the Koniag Alutiiq branch of Sugpiaq ~ Alutiiq of the Alaska Native people.

 The museum is a state-of-the-art facility and is located on the first floor of the "Alutiiq Center" of Kodiak, Alaska.

 Alutiiq Museum is one of three museums in Kodiak.

 The museum is the seventh museum in Alaska and the second "tribal museum" in the United States to be accredited.

 The museum provides tours of its exhibits, laboratory and collections storage facilities to educational groups.

 The museum will accept materials relevant to the prehistoric, historic, and contemporary cultural history of the Native peoples who settled the Koniag Alutiiq
Nation.

 Such materials include, but are not limited to, archaeological, ethnological, photographic, film, audio, archival, and natural history specimens.
</item 5>

<item 6>
Jeonju National Museum
Jeonju National Museum is a national museum located in Jeonju, Jeollabuk-do, South Korea.

 It opened on October 26, 1990 as the ninth South Korean national museum.
</item 6>

<item 7>
Sports Legends Museum at Camden Yards
Sports Legends Museum at Camden Yards was a non-profit sports museum in Baltimore, Maryland, United States, owned and operated by the Babe Ruth Birthplace &
Museum.

 It opened on May 14, 2005, with the daughter of celebrated baseball player Babe Ruth in attendance.

 After ten years of operation the museum closed abruptly on October 12, 2015 after failing to reach an agreement with the Maryland Stadium Authority for the
continued use of Camden Station.

 The 22000 sqft museum was adjacent to the main gate of Oriole Park at Camden Yards and has artifacts and interactive exhibits profiling Maryland’s sports
history.

 Exhibits included such area teams as the Baltimore Orioles, Baltimore Ravens, Baltimore Colts, Maryland Terrapins, Baltimore Elite Giants, Baltimore Black Sox,
and the Baltimore Blast.
</item 7>

<item 8>
Papa Murphy's Park
Papa Murphy's Park (formerly known as the Cal Expo Multi-Use Sports Field Facility and Bonney Field) is a sports venue located on the grounds of Cal Expo in
Sacramento, California.

 The soccer-specific stadium has a capacity of 11,569 and includes a full-sized (120 x 80 yard) soccer field.

 Papa Murphy's Park is the current home of Sacramento Republic FC soccer team and former home of PRO Rugby team, Sacramento Express.
</item 8>

<item 9>
Fanattic Sports Museum
Fanattic Sports Museum (FSM) is a sports museum, dedicated to various types of sports and located in Ecospace Business Park, New Town, Kolkata, India.

 Established in January 2017, FSM is known as the first sports museum in Kolkata as well as in West Bengal.
</item 9>

<item 10>
Camden Yards Sports Complex
The Camden Yards Sports Complex is located in the center of Baltimore, Maryland.

 The complex is composed of multiple buildings and stadiums including Oriole Park at Camden Yards and M&T Bank Stadium.

 The two stadiums are home to the Baltimore Orioles of Major League Baseball and the Baltimore Ravens of the National Football League.

 The complex still houses the recently closed Sports Legends Museum at Camden Yards (a non-profit museum featuring Maryland sports teams).

 Along with the Sports Legends Museum, the Babe Ruth Birthplace and Museum is located approximately two blocks from the main entrance of Camden Yards at Eutaw
Street.

 Geppi's Entertainment Museum is also located in Camden Station, atop the Sports Legends at Camden Yards.

 The complex is more than museums and stadiums.

 It is a location for community events such as the Dew Tour's Panasonic Open in June 2007 and 2008, the Baltimore Marathon, and the African American Festival
which is held every year.
</item 10>

<item 11>
J. Robert Donnelly Husky Heritage Sports Museum
The J. Robert Donnelly Husky Heritage Sports Museum is a public museum located on the University of Connecticut's main campus at Storrs, Connecticut.

 The museum documents and celebrates UConn's intercollegiate athletics.

 Opening its doors on January 19, 2002, the 2,700-square-foot museum was named in honor of benefactor and 1940 Connecticut basketball and football captain J.
Robert (Bob) Donnelly (1971-2005).

 Exhibits include national and regional championship trophies, trading cards, photographs, and various sports memorabilia, as well as a six-screen video wall
replaying moments of triumph for the UConn Huskies.

 A life-size fiberglass sculpture of Jonathan the Husky, UConn's mascot, greets visitors at the museum entrance.

 The Connecticut Basketball Rotunda, featuring NCAA championship trophies and life-size cutouts of Ray Allen and Rebecca Lobo, is among the museum's permanent
exhibits.
</item 11>

<item 12>
Vaillant Arena
Vaillant Arena (Eisstadion Davos) is an arena in Davos, Switzerland.

 It is primarily used for ice hockey and is the home arena of HC Davos.

 It holds 7,080 people, of which 3,280 are seated.

 Every year the Spengler Cup is played in this arena.
</item 12>

<item 13>
The Sports Museum
The Sports Museum (also known as The Sports Museum of New England) is a non-profit museum currently located in the TD Garden in Boston, Massachusetts.

 The museum was founded in 1977 in nearby Cambridge, Massachusetts before eventually moving to Boston to the Garden, which has been home to Celtics and Bruins
for twenty years.

 The museum's exhibits focus on the history of various sports in the Boston area, including the Boston Bruins, Boston Celtics, Boston Red Sox, New England
Patriots, Boston Marathon, New England Revolution, boxing, college sports, and others.

 The museum features diverse sports memorabilia, curiosities, and life-size sculptures of Bobby Orr, Larry Bird, Carl Yastrzemski and Ted Williams by Rhode
Island sculptor Armand LaMontagne.

 The museum is normally open daily between 10 AM and 4 PM, but may close when an event or game is scheduled in the Garden.

 It is located on a subway stop.
</item 13>

<item 14>
Estonian Sports Museum
The Estonian Sports and Olympic Museum, founded in 1963 and modernised in 2001, is the largest sports museum in the Baltic states.

 The museum is located on Rüütli street in Tartu, Estonia and the museum has a small outpost in Otepää that concentrates on the Winter sports.

 Before 2016, Estonian Sports and Olympic Museum was named Estonian Sports Museum.
</item 14>

<item 15>
Speedway Motorsports
Speedway Motorsports, Inc. (SMI) is an American corporation that owns and manages racing facilities that host NASCAR, IndyCar Series, NHRA, World of Outlaws and
other motor racing series.

 The company's headquarters are located at Charlotte Motor Speedway, in the suburbs of Charlotte, NC.

 SMI owns nine racing facilities with a combined seating capacity of approximately 885,000.

 In addition to operating racetracks, SMI owns Performance Racing Network (PRN), U.S. Legends Cars International, and co-owns Motorsports Authentics.
</item 15>

<item 16>
Braves Field
Braves Field was a baseball park in the Northeastern United States, located in Boston, Massachusetts.

 Today the site is home to Nickerson Field on the campus of Boston University.

 The stadium was home of the Boston Braves of the National League from 1915–1952, prior to the Braves' move to Milwaukee in 1953.

 The stadium hosted the 1936 Major League Baseball All-Star Game and Braves home games during the 1948 World Series.

 The Boston Red Sox used Braves Field for their home games in the 1915 and 1916 World Series since the stadium had a larger seating capacity than Fenway Park.

 Braves Field was the site of Babe Ruth's final season, playing for the Braves in 1935.

 From 1929 to 1932, the Boston Red Sox played select regular season games periodically at Braves Field.

 On May 1, 1926, Braves Field hosted the longest baseball game in history – 26 Innings.

 The game ended in a 1–1 tie.
</item 16>

<item 17>
Sports Museum of America
The Sports Museum of America (SmA) was the United States' first national sports museum dedicated to the history and cultural significance of sports in America.

 It opened in May 2008 and closed less than nine months later, in February 2009.
</item 17>

<item 18>
Springfield Park (Wigan)
Springfield Park was a multi-purpose stadium in Wigan, Greater Manchester.

 It was the home ground of Wigan Athletic F.C. until the club moved to the new JJB Stadium (now DW Stadium) after the 1998–99 season.

 At its largest, the stadium held 40,000.

 In its 102-year existence the ground only saw 32 years as a Football League venue, 11 years for Wigan Borough F.C. and 21 years for Wigan Athletic FC, before
it was demolished to make way for a housing estate in 1999.
</item 18>

<item 19>
Stadio del Ghiaccio Gianmario Scola
Stadio del Ghiaccio Gianmario Scola is an indoor sporting arena in Canazei, Italy.

 The capacity of the arena is 3,500 spectators.

 It is the home arena of the Sportiva Hockey Club Fassa ice hockey team of the Serie A ice hockey league.

 The arena also hosted games during the 1994 World Ice Hockey Championships along with the Forum di Assago in Milan and the PalaOnda in Bolzano.
</item 19>

<item 20>
Stax Museum of American Soul Music
The Stax Museum of American Soul Music is a museum located in Memphis, Tennessee, at 926 East McLemore Avenue, the former location of Stax Records.

 It is operated by Soulsville USA, which also operates the adjacent Stax Music Academy.
</item 20>
=== END ITEM id=57eab655fb5b739c ===

=== ITEM id=b7ea32dec255683a ===
Gold sentences and facts:
Sentence 0: The nineteenth season of Law & Order : Special Victims Unit premiered on September 27 , 2017 .
  Fact 0.0: The nineteenth season of Law & Order: Special Victims Unit premiered.
  Fact 0.1: The nineteenth season of Law & Order: Special Victims Unit premiered on September 27, 2017.

Retrieved items:
<item 1>
Law & Order: Special Victims Unit
The first episode , `` Payback '' , premiered on NBC on September 20 , 1999 . Executive producers ( edit ) Executive producer Neal Baer left Law & Order : SVU
as showrunner at the end of season twelve , after eleven years ( seasons 2 -- 12 ) on the show , in order to sign a three - year deal with CBS Studios . Baer
was replaced by former Law & Order : Criminal Intent showrunner Warren Leight . In March 2015 , it was announced that Warren Leight signed a three - year deal
with Sony Pictures Television , that will allow him to work on SVU one more season , its seventeenth . Leight joined the show in season thirteen . It was
announced on March 10 , 2016 that original Law & Order veteran producer Rick Eid would take Leight 's place as showrunner starting in season 18 . Creator Dick
Wolf commented to The Hollywood Reporter , `` I 'm extremely pleased that Rick had decided to rejoin the family and hope that he will be here for years to come
. ''
</item 1>

<item 2>
Law & Order: Special Victims Unit
On May 12 , 2017 , the series was renewed for a nineteenth season , which premiered on September 27 , 2017 . As of January 17 , 2018 , Law & Order : Special
Victims Unit has aired 421 original episodes . Contents ( hide ) 1 Production 1.1 History and development 1.1. 1 Executive producers 1.2 Filming 1.3 Broadcast
history 1.4 Russian adaptation 2 Casting 2.1 Salaries 3 Cast and characters 4 Series overview 5 Episodes 6 Reception 6.1 U.S. television ratings 6.2 Awards and
honors 7 Broadcast and streaming 7.1 Syndication 8 International broadcast 9 References 9.1 Notes 9.2 Bibliography 10 External links Production ( edit ) History
and development ( edit ) The idea for Law & Order : Special . Victims Unit originated with the 1986 `` preppie murder '' case of Robert Chambers , who strangled
Jennifer Levin , a woman he dated whom he later killed during what he claimed was consensual `` rough sex '' in Manhattan 's Central Park .
</item 2>

<item 3>
Law & Order: Special Victims Unit
1999 ( 1999 - 09 - 20 ) -- present Chronology Related shows Law & Order franchise External links Website Law & Order : Special Victims Unit ( often abbreviated
to Law & Order : SVU or just SVU ) is an American police procedural , legal , crime drama television series set in New York City , where it is also primarily
produced . In the style of the original Law & Order , episodes are often `` ripped from the headlines '' or loosely based on real crimes that have received
media attention . Created by Dick Wolf , the series premiered on NBC on September 20 , 1999 , as the second series in Wolf 's successful Law & Order franchise .
Law & Order : Special Victims Unit has been nominated for and won numerous awards , including the 2006 Emmy for Outstanding Lead Actress in a Drama Series for
Mariska Hargitay , the first , and to date only , Emmy to be received by a regular on any Law & Order series . It is the current longest running scripted
non-animated U.S.
</item 3>

<item 4>
Law & Order: Special Victims Unit
During post-production of season 18 , following the announcement that SVU was renewed for a nineteenth season , it was revealed that Rick Eid departed the
series . He will be taking over another Dick Wolf / NBC series . Chicago P.D. It was announced on May 25 , 2017 that original Law & Order and Law & Order :
Criminal Intent showrunner Michael S. Chernuchin would be reprising his role starting on season nineteen . Chernuchin was also co-creator and executive
producing showrunner of Chicago Justice , another Wolf - related show that was canceled by NBC at the end of the 2016 -- 17 TV season . Filming ( edit ) SVU
shooting on location in Central Park at night Many exterior scenes of Law & Order : Special Victims Unit are filmed on location in New York City , Wolf 's
hometown , throughout all five of New York City 's boroughs . As the NYPD encounters varied law enforcement challenges on a daily basis , the backdrop provides
the writers a supply of ideal locations from which to choose . Fort Lee , New Jersey served as the filming location for Detective Elliot Stabler 's residence in
Queens , New York .
</item 4>

<item 5>
*Law & Order: Special Victims Unit* was renewed for a 19th season on May 12, 2017; it premiered September 27. By January 17, 2018, the series had aired 421
original episodes. Its concept was inspired by the 1986 “preppie murder” of Jennifer Levin by Robert Chambers in Manhattan’s Central Park. The article also
covers production, cast, episodes, ratings, awards, and broadcast history.
</item 5>

<item 6>
The latest five episodes of *Law & Order: SVU* are free on NBC.com and the NBC app; all episodes are available to buy on platforms such as iTunes and Amazon
Video. In Australia, Network Ten airs new episodes Thursdays, with Season 19 premiering October 5, 2017, at 9:40 p.m. Channel Nine began showing Season 1 in
August 2017 but stopped after one episode; Ten’s digital channel One had aired early-season repeats.
</item 6>

<item 7>
*Law & Order: Special Victims Unit* premiered September 20, 1999. After moving from Monday to Friday following nine episodes, it built an audience and became a
Top 20 show in its first two seasons, despite Friday’s reputation as a weak time slot. From season five, it aired Tuesdays. It later consistently beat *Law &
Order* in ratings. A 2016 study found its Facebook popularity concentrated in the eastern U.S., especially Albany, and relatively strong in rural
</item 7>

<item 8>
Law & Order: Special Victims Unit
ET , where it stayed until the twelfth season . In the 12th season , SVU moved back to 9 : 00 p.m. to lead in the newest Law & Order spinoff , Law & Order : LA
, until it was pulled from the network in January 2011 to be retooled . SVU moved back to 10 : 00 p.m. on January 12 , 2011 , until the end of the 13th season .
With season 14 , SVU moved back to 9 : 00 p.m. after a two - hour season premiere event on September 26 , 2012 , a position the show has held since . Russian
adaptation ( edit ) In 2007 , the Russian production company Studio 2B purchased the rights to create an adaptation of Law & Order : Special Victims Unit for
Russian television . Titled Закон и порядок : отдел оперативных расследований ( Law & Order : Division of Field Investigation ) , the series stars Alisa Bogart
as Major Olga Bobrova .
</item 8>

<item 9>
Law & Order: Special Victims Unit
ET for the first nine episodes , from September 20 through November 29 , 1999 . It was then shifted to Friday nights at 10 p.m. ET on January 7 , 2000 , and
remained in that time slot through the end of season four on May 16 , 2003 . Beginning with the season five premiere on September 23 , 2003 , SVU moved to
Tuesday nights at 10 : 00 p.m. ET . NBC airs repeats on Saturday nights at varying times and previous episodes are shown on the USA Network on varying days in
marathon blocks With the season eleven premiere on September 23 , 2009 , the series vacated its Tuesday 10 p.m. ET slot because NBC began a prime - time
weeknight Jay Leno series . The new time slot became Wednesday nights at 9 : 00 p.m. ET on NBC , with CTV still airing SVU on Tuesdays at 10 : 00 in Canada .
After the 2010 Winter Olympics on March 3 , 2010 , the time slot for SVU changed again to Wednesdays at 10 p.m.
</item 9>

<item 10>
Law & Order: Special Victims Unit
Gillian Hardwicke served as the SVU ADA during season twelve . In season thirteen , both Cabot and Novak returned as ADAs and since the beginning of season
fourteen , ADA Rafael Barba has been SVU 's prosecutor . In season 13 other big changes happened when Stabler left in the season twelve finale . Detectives Nick
Amaro and Amanda Rollins joined the team filling the void left by Stabler . Amaro brings empathy to his cases while dealing with a stressful home life , whilst
Rollins ' dogged persistence and instincts help her close cases , but her secrets could derail her career . In the current seasons the Manhattan SVU is now run
by Lieutenant Olivia Benson . Episodes ( edit ) Main article : List of Law & Order : Special Victims Unit episodes Law & Order : Special Victims Unit has
concluded its eighteenth season and has started its nineteenth season . Each season has aired on NBC and consists of 19 to 25 episodes , each lasting
approximately forty minutes ( sixty minutes including commercials ) . Season Episodes Originally aired Nielsen ratings First aired Last aired Rank Rating 22
September 20 ,
</item 10>

<item 11>
Law & Order: Special Victims Unit
2017 ( 2017 - 09 - 27 ) TBA TBA TBA Reception ( edit ) U.S. television Ratings ( edit ) Law & Order : Special Victims Unit premiered on Monday , September 20 ,
1999 . After nine episodes , the show was moved to Friday nights , where it found its audience and following its first and second seasons became a Top 20 -
overall show , overcoming the `` Friday night death slot '' phenomenon . Beginning with the season five , the show aired on Tuesdays to compete with CBS '
Judging Amy and ABC 's NYPD Blue . In its later years , Law & Order : Special Victims Unit consistently outperformed Law & Order in the Nielsen ratings for
first run episodes until the latter 's cancellation in 2010 . In 2016 , a New York Times study of the 50 TV shows with the most Facebook Likes found that SVU 's
popularity was `` atypical : generally slightly more popular in rural areas and the Black Belt , but largely restricted to the eastern half of the country . It
's most popular in Albany , N.Y. ; least in Colorado and Utah '' .
</item 11>

<item 12>
*Law & Order: SVU* shifted between 9 and 10 p.m. over several seasons: it moved to 9 p.m. in season 12 to lead into *Law & Order: LA*, returned to 10 p.m. in
January 2011 after that spinoff was pulled, then moved back to 9 p.m. for season 14 in September 2012, where it remained. In 2007, Studio 2B acquired rights to
make a
</item 12>

<item 13>
*Law & Order: Special Victims Unit* is an American English-language police procedural, legal drama, and thriller created by Dick Wolf. At the time described, it
had 19 seasons and 421 episodes. Season 19 premiered on NBC on September 27, 2017, with nine episodes listed. Mariska Hargitay, Kelli Giddish, Ice-T, Peter
Scanavino, and Raúl Esparza starred. Michael Chernuchin became showrunner,
</item 13>

<item 14>
Seasons 12–18 of *Law & Order: SVU* aired from 2010–17, generally comprising 21–24 episodes; average viewership declined overall, from about 8.8 million in
season 12 to 7.4 million in season 18. Season 19 began in September 2017; its premiere drew 5.67 million viewers, while early episodes reached 7.07 million.
Mariska Hargitay won a Golden Globe in
</item 14>

<item 15>
Law & Order: Special Victims Unit
; least in Colorado and Utah '' . Note : Each U.S. network television season starts in late September and ends in late May ( with the exception of the second
and tenth season ) , which coincides with the completion of May sweeps . Season Time slot ( ET ) Episodes First aired Last aired TV season Rank Viewers ( in
millions ) Date Viewers ( in millions ) Date Viewers ( in millions ) Monday 9 : 00 pm ( Episodes 1 -- 9 ) Friday 10 : 00 pm ( Episodes 10 -- 22 ) 22 September
20 , 1999 ( 1999 - 09 - 20 ) 18.43 May 19 , 2000 ( 2000 - 05 - 19 ) 15.11 1999 -- 2000 No. 33 12.18 Friday 10 : 00 pm 21 October 20 , 2000 ( 2000 - 10 - 20 )
13.20 May 11 , 2001 ( 2001 - 05 - 11 ) 15.06 2000 -- 01 No.
</item 15>

<item 16>
Law & Order: Special Victims Unit
`` ' Law & Order : SVU ' Leaves New Jersey Over Nixed Tax Credit & May Move Into ' L&O ' Set '' . Deadline . Mail.com Media . Retrieved June 25 , 2010 . Jump up
^ Mitovich , Matt . `` Fall TV : NBC Announces Premiere Dates '' . TV Guide . Retrieved June 25 , 2009 . Jump up ^ Hibberd , James ( January 10 , 2010 ) . ``
NBC firms up post - ' Leno ' schedule '' . The Hollywood Reporter . Archived from the original on January 23 , 2010 . Retrieved January 22 , 2010 . Jump up ^ ``
Breaking News -- NBC Announces Updated Fall Schedule Premieres '' . The Futon Critic . July 30 , 2010 . Retrieved June 17 , 2012 . Jump up ^ Stanhope , Kate (
January 18 , 2011 ) . `` NBC Benches Law & Order : Los Angeles Following Cast Shake - Up '' . TV Guide . Retrieved June 17 , 2012 .
</item 16>

<item 17>
*Law & Order: SVU* aired Monday at 9 p.m. from its 1999 premiere through November, then Friday at 10 p.m. until May 2003. It moved to Tuesday at 10 p.m. in
September 2003, then Wednesday at 9 p.m. in September 2009, and Wednesday at 10 p.m. in March 2010. NBC and USA aired repeats; the series briefly aired on Syfy
in 2006
</item 17>

<item 18>
Law & Order: Special Victims Unit
The show also briefly ran on Syfy in 2006 . International broadcast ( edit ) In Australia , Law & Order : SVU airs on Network Ten and Australia 's cable channel
Universal Channel ( formerly aired on TV1 which ceased to broadcast in December 2013 ) . In the UK `` Law & Order : SVU '' originally aired on the Hallmark
Channel ( which in 2012 became the Universal Channel ) with a terrestrial TV airing on Channel 5 in 2016 which then switched to Five USA . The UK is two and
half weeks behind the US . In Brazil , Law & Order : SVU also airs on Universal Channel , with weekdays episodes from past seasons and simultaneously , two
episodes after the original airing in the US . Law & Order : SVU is broadcast at 9.30 pm on Tuesdays on TV3 in New Zealand . Series 18 premiered on 11 April
2017 . References ( edit ) Notes ( edit ) Jump up ^ SVU Writers Room ( @ SVUWritersRoom ) ( 7 July 2016 ) . `` First cast read - through of # SVUSeason18 '' (
Tweet ) -- via Twitter .
</item 18>

<item 19>
*Law & Order: Special Victims Unit* (SVU) is a New York City police procedural and legal crime drama created by Dick Wolf. Premiering on NBC on September 20,
1999, it became the second series in the *Law & Order* franchise. Episodes often draw on real crimes. Mariska Hargitay won a 2006 Emmy for Outstanding Lead
Actress in a Drama Series.
</item 19>

<item 20>
Law & Order: Special Victims Unit
The latest 5 episodes can be watched for free on NBC.com and the NBC app . Outside of SVOD and NBC platforms , all episodes can be found on electronic sell -
through platforms such as iTunes and Amazon Video . The show airs every Thursday night , on Network Ten in Australia , with a new episode usually followed by a
repeat and occasionally shows repeats on other nights . Ten 's digital channel One sometimes shows Seasons One - Three on Friday or Saturday nights , but is not
currently airing these seasons at the moment . From the 29th of August 2017 , Channel Nine started airing the first season at a late night slot , which it has
also done with the original Law & Order but stopped after the first episode . It is unknown if it will continue to air on Channel Nine . Season 19 premiered on
Network Ten on October 5th , 2017 at 9 : 40pm . Syndication ( edit ) As of September 2017 , the show is currently reran on fellow NBCUniversal network USA
Network , as well as Ion Television and local stations . The show also briefly ran on Syfy in 2006 .
</item 20>
=== END ITEM id=b7ea32dec255683a ===

=== ITEM id=1d16674e2553b27c ===
Gold sentences and facts:
Sentence 0: Other applications are short - circuit - proof extra-low voltage transformers for toys or doorbell installations .
  Fact 0.0: Other applications are short-circuit-proof extra-low voltage transformers for toys.
  Fact 0.1: Other applications are short-circuit-proof extra-low voltage transformers for doorbell installations.

Retrieved items:
<item 1>
Transformer types
p. 76 . ISBN 9781886606005 . ( hide ) Transformer Types Amorphous metal transformer Austin transformer Autotransformer Buck -- boost transformer Capacitor
voltage transformer Current transformer Distribution transformer Delta - wye transformer Energy efficient transformer Flyback transformer Grounding transformer
Instrument transformer Isolation transformer Dry Isolation transformer Linear variable differential transformer Modulation transformer Neon - sign transformer
Padmount transformer Paraformer Planar transformers Rotary transformer Rotary variable differential transformer Scott - T transformer Trigger transformer
Variable - frequency transformer Zigzag transformer Coils Hybrid coil Induction coil Oudin coil Polyphase coil Repeating coil Tesla coil Trembler coil Topics
Agbioeletric Balun Buchholz relay Bushing Center tap Circle diagram Condition monitoring of transformers Copper loss Dissolved gas analysis Electrical
insulation paper Growler High - leg delta Induction regulator Leakage inductance Magnet wire Metadyne Open - circuit test Polarity Polychlorinated biphenyl
Prolec GE Quadrature booster Resolver Resonant inductive coupling Severity factor Short - circuit test Stacking factor Synchro Tap changer Toroidal inductors
and transformers Transformer oil Transformer oil testing Transformer utilization factor Vector group Retrieved from `` https://en.wikipedia.org/w/index.
</item 1>

<item 2>
Transformer types
Audio transformers were originally designed to connect different telephone systems to one another while keeping their respective power supplies isolated , and
are still commonly used to interconnect professional audio systems or system components , to eliminate buzz and hum . Such transformers typically have a 1 : 1
ratio between the primary and the secondary . These can also be used for splitting signals , balancing unbalanced signals , or feeding a balanced signal to
unbalanced equipment . Transformers are also used in DI boxes to convert high - impedance instrument signals ( e.g. , bass guitar ) to low impedance signals to
enable them to connect to a microphone input on the mixing console . A particularly critical component is the output transformer of a valve amplifier . Valve
circuits for quality reproduction have long been produced with no other ( inter-stage ) audio transformers , but an output transformer is needed to couple the
relatively high impedance ( up to a few hundred ohms depending upon configuration ) of the output valve ( s ) to the low impedance of a loudspeaker . ( The
valves can deliver a low current at a high voltage ; the speakers require high current at low voltage . ) Most solid - state power amplifiers need no output
transformer at all .
</item 2>

<item 3>
Transformer types
It acts then both as a voltage transformer and as a magnetic ballast . Other applications are short - circuit - proof extra-low voltage transformers for toys or
doorbell installations . Resonant transformer ( edit ) Further information : Resonant inductive coupling Further information : Tesla coil § Resonant transformer
A resonant transformer is a transformer in which one or both windings has a capacitor across it and functions as a tuned circuit . Used at radio frequencies ,
resonant transformers can function as high Q factor bandpass filters . The transformer windings have either air or ferrite cores and the bandwidth can be
adjusted by varying the coupling ( mutual inductance ) . One common form is the IF ( intermediate frequency ) transformer , used in superheterodyne radio
receivers . They are also used in radio transmitters . Resonant transformers are also used in electronic ballasts for gas discharge lamps , and high voltage
power supplies . They are also used in some types of switching power supplies . Here the short - circuit inductance value is an important parameter that
determines the resonance frequency of the resonant transformer .
</item 3>

<item 4>
Transformer types
1 Constant voltage transformer 1.12 Ferrite core 1.12. 1 Planar transformer 1.13 Oil cooled transformer 1.14 Cast resin transformer 1.15 Isolating transformer 2
Instrument transformer 2.1 Current transformer 2.2 Voltage transformer or potential transformer 2.3 Combined instrument transformer 3 Pulse transformer 4 RF
transformer 4.1 Air - core transformer 4.2 Ferrite - core transformer 4.3 Transmission - line transformer 4.4 Balun 5 IF transformer 6 Audio transformer 6.1
Loudspeaker transformer 6.2 Output transformer 6.3 Small signal transformer 6.4 Interstage and coupling transformers 7 Other types 7.1 Transactor 7.2 Hedgehog
7.3 Variometer and variocoupler 7.4 Rotary transformer 7.5 Variable differential transformer 7.6 Resolver and synchro 8 See also 9 References Power transformers
( edit ) Laminated core ( edit ) Laminated core transformer This is the most common type of transformer , widely used in electric power transmission and
appliances to convert mains voltage to low voltage to power electronic devices .
</item 4>

<item 5>
Transformer types
Transformer types - wikipedia Transformer types Jump to : navigation , search Circuit symbols Transformer with two windings and iron core . Transformer with
three windings . The dots show the relative configuration of the windings . Transformer with electrostatic screen preventing capacitive coupling between the
windings . An electric arc furnace the transformer has heavy copper bus for the low voltage winding , which can be rated for tens of thousands of amperes . They
are immersed in oil for cooling and insulation , and are designed to survive frequent short circuits . A variety of types of electrical transformer are made for
different purposes . Despite their design differences , the various types employ the same basic principle as discovered in 1831 by Michael Faraday , and share
several key functional parts . Contents ( hide ) 1 Power transformers 1.1 Laminated core 1.2 Toroidal 1.3 Autotransformer 1.4 Variable autotransformer 1.5
Induction regulator 1.6 Polyphase transformer 1.7 Grounding transformer 1.8 Phase - shifting transformer 1.9 Variable - frequency transformer 1.10 Leakage or
stray field transformers 1.10.
</item 5>

<item 6>
Transformer types
Jump up ^ Philips PM3311 Oscilloscope service manual Section 6.2. 16 ( describing the switch mode power supply ) , `` The unregulated d.c. voltage is applied in
the form of pulses to a resonant transformer T1602 ... '' Jump up ^ `` Planar Transformer on a PCB '' Jump up ^ ANSI IEEE Standard C57. 12.00 General
Requirements for Liquid - Immersed Distribution , Power and Regulating Transformers , 2000 Jump up ^ page 9 Jump up ^ UNEP Chemicals ( 1999 ) . Guidelines for
the Identification of PCBs and Materials Containing PCBs ( PDF ) . United Nations Environment Programme . p. 2 . Retrieved 2007 - 11 - 07 . Jump up ^ ( 1 ) Jump
up ^ ( 2 ) Jump up ^ `` Measurement Canada Standard Dwg . No. 3400 D3 Delta Connected CTs '' ( PDF ) . MEASUREMENT CANADA . Retrieved 12 December 2012 .
</item 6>

<item 7>
Transformer types
For voltage ratios that do n't exceed about 3 : 1 , an autotransformer is cheaper , lighter , smaller , and more efficient than an isolating ( two - winding )
transformer of the same rating . Large three - phase autotransformers are used in electric power distribution systems , for example , to interconnect 33 kV and
66 kV sub-transmission networks . Variable autotransformer ( edit ) Variable autotransformer Main article : Autotransformer § Variable autotransformers By
exposing part of the winding coils of an autotransformer , and making the secondary connection through a sliding carbon brush , an autotransformer with a near -
continuously variable turns ratio can be obtained , allowing for wide voltage adjustment in very small increments . Induction regulator ( edit ) Main article :
Induction regulator The induction regulator is similar in design to a wound - rotor induction motor but it is essentially a transformer whose output voltage is
varied by rotating its secondary relative to the primary -- i.e. , rotating the angular position of the rotor . It can be seen as a power transformer exploiting
rotating magnetic fields .
</item 7>

<item 8>
Transformer types
Loudspeaker transformer ( edit ) Loudspeaker transformer in old radio In the same way that transformers create high voltage power transmission circuits that
minimize transmission losses , loudspeaker transformers can power many individual loudspeakers from a single audio circuit operated at higher than normal
loudspeaker voltages . This application is common in public address applications . Such circuits are commonly referred to as constant - voltage speaker systems
. Such systems are also known by the nominal voltage of the loudspeaker line , such as 25 - , 70 - and 100 - volt speaker systems ( the voltage corresponding to
the power rating of a speaker or amplifier ) . A transformer steps up the output of the system 's amplifer to the distribution voltage . At the distant
loudspeaker locations , a step - down transformer matches the speaker to the rated voltage of the line , so the speaker produces rated nominal output when the
line is at nominal voltage . Loudspeaker transformers commonly have multiple primary taps to adjust the volume at each speaker in steps .
</item 8>

<item 9>
Transformer types
Audio transformers are those specifically designed for use in audio circuits to carry audio signal . They can be used to block radio frequency interference or
the DC component of an audio signal , to split or combine audio signals , or to provide impedance matching between high impedance and low impedance circuits ,
such as between a high impedance tube ( valve ) amplifier output and a low impedance loudspeaker , or between a high impedance instrument output and the low
impedance input of a mixing console . Audio transformers that operate with loudspeaker voltages and current are larger than those that operate at microphone or
line level , which carry much less power . Bridge transformers connect 2 - wire and 4 - wire communication circuits . Being magnetic devices , audio
transformers are susceptible to external magnetic fields such as those generated by AC current - carrying conductors . `` Hum '' is a term commonly used to
describe unwanted signals originating from the `` mains '' power supply ( typically 50 or 60 Hz ) . Audio transformers used for low - level signals , such as
those from microphones , often include magnetic shielding to protect against extraneous magnetically coupled signals .
</item 9>

<item 10>
Graph query row:
transformer: extra-low voltage transformer
relationship: RELATED_TO
connected_entity: toys
fact: None
context: None
</item 10>

<item 11>
Transformer types
1 Uses 1.11 Resonant transformer 1.11. 1 Constant voltage transformer 1.12 Ferrite core 1.12.
</item 11>

<item 12>
Graph query row:
transformer: extra-low voltage transformer
relationship: RELATED_TO
connected_entity: doorbell installations
fact: None
context: None
</item 12>

<item 13>
Transformer types
RF transformer ( edit ) There are several types of transformer used in radio frequency ( RF ) work . Laminated steel is not suitable for RF . Air - core
transformer ( edit ) These are used for high frequency work . The lack of a core means very low inductance . All current excites current and induces secondary
voltage which is proportional to the mutual inductance . Such transformers may be nothing more than a few turns of wire soldered onto a printed circuit board .
Ferrite - core transformer ( edit ) Ferrite - core transformers are widely used in impedance matching transformers for RF , especially for baluns ( see below )
for TV and radio antennas . Many only have one or two turns . Transmission - line transformer ( edit ) For radio frequency use , transformers are sometimes made
from configurations of transmission line , sometimes bifilar or coaxial cable , wound around ferrite or other types of core . This style of transformer gives an
extremely wide bandwidth but only a limited number of ratios ( such as 1 : 9 , 1 : 4 or 1 : 2 ) can be achieved with this technique .
</item 13>

<item 14>
Transformer types
The epoxy protects the windings from dust and corrosive atmospheres . However , because the molds for casting the coils are only available in fixed sizes , the
design of the transformers is less flexible , which may make them more costly if customized features ( voltage , turns ratio , taps ) are required . Isolating
transformer ( edit ) An isolation transformer links two circuits magnetically , but provides no metallic conductive path between the circuits . An example
application would be in the power supply for medical equipment , when it is necessary to prevent any leakage from the AC power system into devices connected to
a patient . Special purpose isolation transformers may include shielding to prevent coupling of electromagnetic noise between circuits , or may have reinforced
insulation to withstand thousands of volts of potential difference between primary and secondary circuits . Instrument transformer ( edit ) Main article :
Instrument transformer Instrument transformers Instrument transformers are typically used to operate instruments from high voltage lines or high current
circuits , safely isolating measurement and control circuitry from the high voltages or currents . The primary winding of the transformer is connected to the
high voltage or high current circuit , and the meter or relay is connected to the secondary circuit .
</item 14>

<item 15>
Transformer types
MEASUREMENT CANADA . Retrieved 12 December 2012 . Jump up ^ Network Protection & Automation , AREVA 2002 Jump up ^ `` The combined transformer - an optimal
solution för HV substations , p. 1 '' ( PDF ) . Retrieved 9 July 2013 . Jump up ^ `` Combined instrument transformer , PVA 123 , p. 2 '' ( PDF ) . Retrieved 9
July 2013 . Jump up ^ Khanchandani , M.D. Singh , K.B. ( 2008 ) . Power electronics ( 2nd ed . ) . New Delhi : Tata McGraw - Hill . p. 76 . ISBN 9780070583894 .
Jump up ^ `` Air Core Transformers '' , Virtual Institute of Applied Science , Retrieved June 8 , 2016 Jump up ^ Rumsey , Francis ; McCormick , Tim ( 2009 ) .
Sound and recording ( 6th ed . ) . Oxford , UK : Focal Press . p. 356 . ISBN 978 - 0 - 240 - 52163 - 3 .
</item 15>

<item 16>
Transformer types
They are mostly tuned transformers , containing a threaded ferrite slug that is screwed in or out to adjust IF tuning . The transformers are usually canned (
shielded ) for stability and to reduce interference . Audio transformer ( edit ) Two speaker - level audio transformers in a tube amplifier are seen on the left
. The power supply toroidal transformer is on right Five audio transformers for various line level purposes . The two black boxes on the left contain 1 : 1
transformers for splitting signals , balancing unbalanced signals , or isolating two different AC ground systems to eliminate buzz and hum . The two cylindrical
metal cases fit into octal sockets ; each one contains a 1 : 1 line transformer , the first is rated at 600 ohms , the second is rated at 15,000 ohms . On the
far right is a DI unit ; its 12 : 1 transformer ( with yellow insulation ) changes a high impedance unbalanced input to a low impedance balanced output . Audio
transformers are those specifically designed for use in audio circuits to carry audio signal .
</item 16>

<item 17>
Transformer types
Measurement of high voltages is possible by the potential transformers . Combined instrument transformer ( edit ) Combined instrument transformer A combined
instrument transformer encloses a current transformer and a voltage transformer in the same transformer . There are two main combined current and voltage
transformer designs : oil - paper insulated and SF insulated . One advantage of applying this solution is reduced substation footprint , due to reduced number
of transformers in a bay , supporting structures and connections as well as lower costs for civil works , transportation and installation . Pulse transformer (
edit ) Bothhand TS6121A pulse transformer A pulse transformer is a transformer that is optimised for transmitting rectangular electrical pulses ( that is ,
pulses with fast rise and fall times and a relatively constant amplitude ) . Small versions called signal types are used in digital logic and telecommunications
circuits , often for matching logic drivers to transmission lines . Medium - sized power versions are used in power - control circuits such as camera flash
controllers . Larger power versions are used in the electrical power distribution industry to interface low - voltage control circuitry to the high - voltage
gates of power semiconductors .
</item 17>

<item 18>
Transformer types
Variable - frequency transformer ( edit ) Main article : Variable - frequency transformer A variable - frequency transformer is a specialized three - phase
power transformer which allows the phase relationship between the input and output windings to be continuously adjusted by rotating one half . They are used to
interconnect electrical grids with the same nominal frequency but without synchronous phase coordination . Leakage or stray field transformers ( edit ) Leakage
transformer A leakage transformer , also called a stray - field transformer , has a significantly higher leakage inductance than other transformers , sometimes
increased by a magnetic bypass or shunt in its core between primary and secondary , which is sometimes adjustable with a set screw . This provides a transformer
with an inherent current limitation due to the loose coupling between its primary and the secondary windings . In this case , it is short - circuit inductance
which is actually acting as a current limiting parameter . The output and input currents are low enough to prevent thermal overload under all load conditions --
even if the secondary is shorted . Uses ( edit ) Leakage transformers are used for arc welding and high voltage discharge lamps ( neon lights and cold cathode
fluorescent lamps , which are series connected up to 7.5 kV AC ) .
</item 18>

<item 19>
Transformer types
This is a common method used in portable current measuring instruments but permanent installations use more economical types of current transformer . Voltage
transformer or potential transformer ( edit ) Voltage transformers ( VT ) , also called potential transformers ( PT ) , are a parallel connected type of
instrument transformer , used for metering and protection in high - voltage circuits or phasor phase shift isolation . They are designed to present negligible
load to the supply being measured and to have an accurate voltage ratio to enable accurate metering . A potential transformer may have several secondary
windings on the same core as a primary winding , for use in different metering or protection circuits . The primary may be connected phase to ground or phase to
phase . The secondary is usually grounded on one terminal . There are three primary types of voltage transformers ( VT ) : electromagnetic , capacitor , and
optical . The electromagnetic voltage transformer is a wire - wound transformer . The capacitor voltage transformer uses a capacitance potential divider and is
used at higher voltages due to a lower cost than an electromagnetic VT . An optical voltage transformer exploits the electrical properties of optical materials
. Measurement of high voltages is possible by the potential transformers .
</item 19>

<item 20>
Transformer types
Applications : Intermediate frequency ( IF ) transformer in superheterodyne radio receiver Tank transformers in radio transmitters Tesla coil CCFL inverter
Oudin coil ( or Oudin resonator ; named after its inventor Paul Oudin ) D'Arsonval apparatus Ignition coil or induction coil used in the ignition system of a
petrol engine Electrical breakdown and insulation testing of high voltage equipment and cables . In the latter case , the transformer 's secondary is resonated
with the cable 's capacitance . Constant voltage transformer ( edit ) See also : Voltage regulator § Constant - voltage transformer By arranging particular
magnetic properties of a transformer core , and installing a ferro - resonant tank circuit ( a capacitor and an additional winding ) , a transformer can be
arranged to automatically keep the secondary winding voltage relatively constant for varying primary supply without additional circuitry or manual adjustment .
Ferro - resonant transformers run hotter than standard power transformers , because regulating action depends on core saturation , which reduces efficiency .
The output waveform is heavily distorted unless careful measures are taken to prevent this . Saturating transformers provide a simple rugged method to stabilize
an AC power supply .
</item 20>
=== END ITEM id=1d16674e2553b27c ===

=== ITEM id=6b69a28f8669915d ===
Gold sentences and facts:
Sentence 0:  The album was Prince's third to be released that year (along with "Chaos and Disorder" and the soundtrack album of the Spike Lee movie "Girl 6"), which made 1996 one of the most prolific years for material released by Prince.
  Fact 0.0: The album was Prince's third album released in 1996.
  Fact 0.1: One of Prince's other 1996 releases was "Chaos and Disorder".
  Fact 0.2: One of Prince's other 1996 releases was the soundtrack album of the Spike Lee movie "Girl 6".
  Fact 0.3: 1996 was one of the most prolific years for material released by Prince.
Sentence 1:  His production company, 40 Acres and a Mule Filmworks, has produced over 35 films since 1983.
  Fact 1.0: Prince's production company is 40 Acres and a Mule Filmworks.
  Fact 1.1: 40 Acres and a Mule Filmworks has produced over 35 films since 1983.

Retrieved items:
<item 1>
Rob Bottin
Robin R. Bottin (born April 1, 1959) is an American special make-up effects creator.

 Known for his collaborations with directors John Carpenter, Paul Verhoeven and David Fincher, Bottin worked with Carpenter on both "The Fog" and "The Thing",
with Verhoeven on "RoboCop", "Total Recall" and "Basic Instinct", and with Fincher on "Se7en" and "Fight Club".

 His other film credits include "Legend", "Innerspace" and "Fear and Loathing in Las Vegas".
</item 1>

<item 2>
Alain Jessua
Alain Jessua (born 16 January 1932) is a French film director and screenwriter.

 He directed ten films between 1956 and 1997.

 He worked as assistant director for Jacques Becker on the set of "Casque d'or", with Max Ophüls for "Madame de..." and "Lola Montès" and with Marcel Carné on
"Wasteland". "

Léon la lune" his first short film won the influential Prix Jean Vigo in 1957.

 He directed first feature film in 1963 "La vie à l'envers" that won Best First Film at Venice Film Festival, in 1964.
</item 2>

<item 3>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 3>

<item 4>
The Doom Generation
The Doom Generation is a 1995 American dark comedy film written and directed by Gregg Araki.

 It stars James Duval, Rose McGowan, and Johnathon Schaech.

 The film follows two troubled teenage lovers Amy Blue (McGowan) and Jordan White (Duval) who pick up a young handsome drifter named Xavier Red (Schaech).

 After he accidentally kills a store's clerk, the trio embarks on a journey full of sex, violence, and people from Amy's past.

 Billed as "A Heterosexual Movie by Gregg Araki", "The Doom Generation" is the second film in the director's trilogy known as the "Teenage Apocalypse Trilogy",
the first being "Totally Fucked Up" (1993) and the last one "Nowhere" (1997).

 The characters of Amy Blue and Jordan White are based on the Mark Beyer comic strip "Amy and Jordan".
</item 4>

<item 5>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 5>

<item 6>
Kathryn Bigelow
Kathryn Ann Bigelow ( ; born November 27, 1951) is an American director, producer, and writer.

 Her films include the vampire Western horror film "Near Dark" (1987), the action crime film "Point Break" (1991), the science fiction action thriller "Strange
Days" (1995), the mystery thriller "The Weight of Water" (2000), the submarine thriller "" (2002), the war film "The Hurt Locker" (2008), the action thriller
war film "Zero Dark Thirty" (2012), the short film "Last Days" (2014), and the period crime drama "Detroit" (2017).

 "The Hurt Locker" won the 2009 Academy Award for Best Picture and the BAFTA Award for Best Film, and was nominated for the 2010 Golden Globe Award for Best
Drama.

 She has also acted as producer and writer for many of her films.
</item 6>

<item 7>
List of accolades received by The Sixth Sense
"The Sixth Sense" is an American supernatural thriller film, written and directed by M. Night Shyamalan.

 The film was released on August 6, 1999, grossing over $26,600,000 on its opening weekend and ranking first place at the box office.

 Overall the film grossed over $293,500,000 domestically and $672,800,000 worldwide, which is approximately 16.8 times its budget of $40 million.

 "The Sixth Sense" was well received by critics, with an approval rating of 85% from review aggregator Rotten Tomatoes.
</item 7>

<item 8>
Girl 6
Girl 6 is a 1996 American comedy-drama film by director Spike Lee about a phone sex operator.

 Theresa Randle played the title character, and playwright Suzan-Lori Parks wrote the screenplay.

 The soundtrack is composed entirely of songs written by Prince.

 The film was screened in the Un Certain Regard section at the 1996 Cannes Film Festival.

 Directors Quentin Tarantino and Ron Silver make cameo appearances as film directors at a pair of interesting auditions.

 It is the first film directed by Lee in which he did not write the screenplay.
</item 8>

<item 9>
Cannibal boom
Only four other cannibal films were made after 1981 until the fad's conclusion in 1988 with Antonio Climati's "Natura Contro".
</item 9>

<item 10>
Six Cylinder Love
Six Cylinder Love is a lost 1923 silent film comedy produced and distributed by Fox Film and directed by Elmer Clifton.

 It is based on a popular 1921 Broadway play and stars Ernest Truex from the play.

 Also appearing in the film from the Broadway play were Donald Meek and Ralph Sipperly.
</item 10>

<item 11>
Still Kicking (film)
Still Kicking: Six Artistic Women of Project Arts & Longevity is a 2006 32-minute documentary film by Pacific Grove filmmaker Greg Young, featuring six Bay Area
women role models over 85 years old who remained artistically active.

 The catalyst for Young's film was Amy Gorman and Frances Kandl's Project Arts & Longevity through which they were exploring the link between longevity and
artistic vitality.

 Along with the film the joint project resulted in a book entitled Aging Artfully.
</item 11>

<item 12>
Chris Gorak
Chris Gorak is an American film director who started as an art director and production designer.

 He directed the 2006 film "Right at Your Door" and the 2011 film "The Darkest Hour".

 Gorak began working in the film industry in the 1990s as an art director.

 In the 2000s, he worked on several films as production designer before becoming a film director.
</item 12>

<item 13>
Emancipation (Prince album)
Emancipation is the nineteenth studio album by American recording artist Prince.

 It was released on November 19, 1996 by NPG Records and EMI Records.

 The title refers to Prince's freedom from his contract with Warner Bros.

 Records after 18 years, with which he had a contentious relationship.

 The album was Prince's third to be released that year (along with "Chaos and Disorder" and the soundtrack album of the Spike Lee movie "Girl 6"), which made
1996 one of the most prolific years for material released by Prince.
</item 13>

<item 14>
Mel Gibson filmography
Mel Gibson, AO, is an American actor, director, producer and screenwriter who made his acting debut on the Australian television drama series "The Sullivans"
(1976– 1983).

 While a student at the National Institute of Dramatic Art in Sydney, he was given an uncredited role in "I Never Promised You a Rose Garden" and subsequently
appeared as a leading actor in the micro budget surf drama "Summer City" (both in 1977).

 Gibson rose to prominence during the Australian New Wave cinema movement in the early 1980s, having appeared in his breakthrough role in George Miller's
dystopian action film "Mad Max" (1979), portraying the eponymous hero.

 He reprised the role in its sequels, "Mad Max 2" (1981) and "Mad Max Beyond Thunderdome" (1985).

 He appeared in Peter Weir's war drama "Gallipoli" (1981) and the romantic drama "The Year of Living Dangerously" (1982).
</item 14>

<item 15>
Woman's film
The woman's film is a film genre which includes women-centered narratives, female protagonists and is designed to appeal to a female audience.

 Woman's films usually portray "women's concerns" such as problems revolving around domestic life, the family, motherhood, self-sacrifice, and romance.

 These films were produced from the silent era through the 1950s and early 1960s, but were most popular in the 1930s and 1940s, reaching their zenith during
World War II.

 Although Hollywood continued to make films characterized by some of the elements of the traditional woman's film in the second half of the 20th century, the
term itself disappeared in the 1960s.

 The work of directors George Cukor, Douglas Sirk, Max Ophüls, and Josef von Sternberg has been associated with the woman's film genre.

 Joan Crawford, Bette Davis, and Barbara Stanwyck were some of the genre's most prolific stars.
</item 15>

<item 16>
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
</item 16>

<item 17>
Theresa Randle
Theresa E. Randle (born December 27, 1964) is an American actress.

 She has appeared in films such as "Malcolm X" (1992), "Sugar Hill" (1994), "Beverly Hills Cop III" (1994), "Bad Boys" (1995), "Girl 6" (1996), "Space Jam"
(1996), "Spawn" (1997), and "Bad Boys II" (2003).
</item 17>

<item 18>
The Human Centipede 2 (Full Sequence)
The Human Centipede 2 (Full Sequence) is a 2011 Dutch black and white exploitation-horror film written, directed, and co-produced by Dutch filmmaker Tom Six.

 The sequel to Six's 2009 film "The Human Centipede (First Sequence)", the film stars Laurence R. Harvey as a mentally impaired English man who watches and
becomes obsessed with the first "Human Centipede" film, and decides to make his own "centipede" consisting of twelve people, including Ashlynn Yennie, an
actress from the first film.
</item 18>

<item 19>
Dirty Girl (2010 film)
Dirty Girl is a 2010 American coming of age comedy-drama film written and directed by Abe Sylvia.

 It stars Juno Temple, Milla Jovovich and William H. Macy.

 It premiered at the 2010 Toronto International Film Festival on September 12, 2010.

 It was distributed theatrically by The Weinstein Company on October 7, 2011.
</item 19>

<item 20>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 20>
=== END ITEM id=6b69a28f8669915d ===
