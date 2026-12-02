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

=== ITEM id=e825acdcf211b656 ===
Gold sentences and facts:
Sentence 0:  He finished second to Paul Hornung in voting for the Heisman Trophy in 1956.
  Fact 0.0: The person finished second in voting for the Heisman Trophy in 1956.
  Fact 0.1: Paul Hornung finished first in that Heisman Trophy voting in 1956.
Sentence 1: Paul Vernon Hornung (born December 23, 1935), nicknamed "The Golden Boy", is a former professional American football player, a Hall of Fame running back for the Green Bay Packers of the National Football League (NFL) from 1957 to 1966, winning four NFL titles and the first Super Bowl.
  Fact 1.0: Paul Vernon Hornung was born on December 23, 1935.
  Fact 1.1: Paul Vernon Hornung is nicknamed "The Golden Boy".
  Fact 1.2: Paul Vernon Hornung is a former professional American football player.
  Fact 1.3: Paul Vernon Hornung is a Hall of Fame running back.
  Fact 1.4: Paul Vernon Hornung played for the Green Bay Packers of the National Football League (NFL).
  Fact 1.5: Paul Vernon Hornung played for the Green Bay Packers from 1957 to 1966.
  Fact 1.6: Paul Vernon Hornung won four NFL titles.
  Fact 1.7: Paul Vernon Hornung won the first Super Bowl.

Retrieved items:
<item 1>
Jim O'Brien (American football)
Jim O'Brien (born February 2, 1947) is a former American football placekicker in the National Football League.

 He played for the Baltimore Colts from 1970 to 1972 and the Detroit Lions in 1973.

 He also played wide receiver, catching the bulk of his career passes during the 1972 season while still performing his kicking duties.

 His short career was less than stellar, posting a 55.6 percentage making 60 of 108 field goal attempts.

 His shining moment came in the closing moments of Super Bowl V in January 1971, where he kicked a 32-yard field goal with only five seconds remaining in the
game to break a tie and give the Colts the victory over the Dallas Cowboys 16–13.

 Before kicking the field goal, teammates saw that O'Brien was so nervous, he tried to take some of the artificial turf off the field to figure out the wind,
thinking the field was regular grass.

 Because of his singular moment kicking the Super Bowl-winning field goal, NFL Films named him the #9 "One-Hit Wonder" of all time.
</item 1>

<item 2>
2012 Texas A&amp;M vs. Alabama football game
The 2012 Texas A&M vs. Alabama football game was a college football game between the Texas A&M Aggies and Alabama Crimson Tide at Bryant–Denny Stadium in
Tuscaloosa, Alabama.

 This was the game where Texas A&M freshman quarterback and eventual Heisman Trophy winner Johnny Manziel completed 24 of 31 passes, had 253 passing yards, and
two passing touchdowns with 92 rushing yards to help No. 15 Texas A&M upset No. 1 Alabama 29–24, which led him to being the first freshman to win the Heisman
Trophy.
</item 2>

<item 3>
Jack Kaiser
John Warren Kaiser (born October 6, 1926) is Athletics Director Emeritus at St. John's University in Queens, NY.

 He was an American baseball player, college coach, and administrator.

 As a player, he helped St. John's to the 1949 College World Series.

 After a brief minor league career, he became head coach at St. John's and led the now-named St. John's Red Storm baseball team to eleven postseason
appearances, including three trips to the College World Series in his 18-year career as head coach.

 He then became athletic director at St. John's, and was instrumental in the establishment of the Big East Conference.

 He was inducted into the ABCA Hall of Fame in 1979, and the Big East Conference Baseball Tournament Most Outstanding Player Award is named in his honor.

 Jack Kaiser Stadium, home baseball field of the Red Storm, is also named in his honor.
</item 3>

<item 4>
Heisman Trophy
The Heisman Memorial Trophy (usually known colloquially as the Heisman Trophy or The Heisman), is awarded annually to the most outstanding player in college
football in the United States whose performance best exhibits the pursuit of excellence with integrity.

 Winners epitomize great ability combined with diligence, perseverance, and hard work.

 It is presented by the Heisman Trophy Trust in early December before the postseason bowl games.
</item 4>

<item 5>
Frank A. Armstrong
Frank Alton Armstrong Jr. (May 24, 1902 – August 20, 1969) was a lieutenant general of the United States Air Force.

 As a brigadier general in the United States Army Air Forces during World War II, he was the inspiration for the main character in the novel and subsequent
film, "Twelve O'Clock High."

 After the war, he held a variety of senior leadership positions prior to and following the establishment of the USAF as an independent service in 1947.

 Promoted to major general in 1950, he advanced to lieutenant general in 1956 and retired at that rank in 1962.
</item 5>

<item 6>
1997 Tennessee Volunteers football team
However, the Vols' defense could not stop Nebraska's rushing attack, giving up more than 400 yards on the ground in a 42–17 loss.

 As a senior, Manning won numerous awards.

 He was a consensus first-team All-American and won the Maxwell Award, the Davey O'Brien Award, the Johnny Unitas Award, and the Best College Football Player
ESPY Award, among others.

 However, he did not win the Heisman Trophy, finishing runner-up to Charles Woodson, a CB from Michigan, and the only defensive player ever to win the Heisman
Trophy.
</item 6>

<item 7>
Terry Baker
Terry Wayne Baker (born May 5, 1941) is a former American football and basketball player.

 He played college football and college basketball at the Oregon State University.

 He played as a quarterback for the Oregon State Beavers football team from 1960 to 1962, winning the Heisman Trophy as senior.

 In the spring of his senior year, he played in the Final Four of the 1963 NCAA Men's Division I Basketball Tournament with the Oregon State Beavers men's
basketball team.

 To date, he is the only athlete to win a Heisman Trophy and play in the Final Four.

 Baker was the first overall pick in the 1963 NFL draft and played with the Los Angeles Rams of the National Football League (NFL) from 1963 to 1965.

 He then played for one season in the Canadian Football League (CFL) with the Edmonton Eskimos, in 1966.

 Baker was inducted into the College Football Hall of Fame in 1982.
</item 7>

<item 8>
1997 Tennessee Volunteers football team
The 1997 Tennessee Volunteers football team represented the University of Tennessee during the 1997 NCAA Division I-A football season.

 Quarterback Peyton Manning had already completed his degree in three years, and had been projected to be the top overall pick in the 1997 NFL Draft, but
returned to Tennessee for his senior year.

 The Volunteers opened the season with victories against Texas Tech and UCLA, but for the third time in his career, Manning fell to Florida, 33–20.

 The Vols won the rest of their regular season games, finishing 10–1, and advanced to the SEC Championship Game against Auburn.

 Down 20–7, Manning led the Vols to a 30–29 victory.

 Throwing for four touchdowns, he was named the game's MVP, but injured himself in the process.

 The #3 Vols were matched up with #2 Nebraska in the Orange Bowl.

 Had Tennessee won and top-ranked Michigan lost to Washington State in the Rose Bowl, the Vols would have been expected to win the national championship.
</item 8>

<item 9>
Johnny Majors
John Terrill Majors (born May 21, 1935) is a former American football player and coach.

 A standout halfback at the University of Tennessee, he was an All-American in 1956 and a two-time winner of the Southeastern Conference Most Valuable Player
award, in 1955 and 1956.

 He finished second to Paul Hornung in voting for the Heisman Trophy in 1956.

 Majors served as the head football coach at Iowa State University (1968–1972), the University of Pittsburgh (1973–1976, 1993–1996), and Tennessee (1977–1992),
compiling a career college football record of 185–137–10.

 His 1976 Pittsburgh squad won a national championship after capping a 12–0 season with a victory in the Sugar Bowl.

 Majors was inducted into the College Football Hall of Fame as a player in 1987.
</item 9>

<item 10>
1905 Alabama Crimson White football team
The 1905 Alabama Crimson White football team (variously "Alabama", "UA" or "Bama") represented the University of Alabama in the 1905 Southern Intercollegiate
Athletic Association football season.

 It was Alabama's 13th overall and 10th season as a member of the Southern Intercollegiate Athletic Association (SIAA).

 The team was led by head coach Jack Leavenworth, in his first year, and played their home games at both the University of Alabama Quad in Tuscaloosa and the
Birmingham Fairgrounds in Birmingham, Alabama.

 They finished the season with a record of six wins and four losses (6–4 overall, 4–4 in the SIAA).
</item 10>

<item 11>
Frank Eliscu
Frank Eliscu (1912–1996) was an American sculptor and art teacher who designed and created the Heisman Memorial Football Trophy in 1935 when he was only 20
years old.

 The first Heisman Trophy, a strong young bull of a football player cast in bronze, was presented to a college football player in 1935, and is considered one of
the greatest honors a college athlete can receive.

 Over the years the Heisman Committee has paid tribute to Eliscu and his creation several times, and in 1985, the Heisman Committee invited him to speak at the
50th Anniversary Heisman ceremonies.
</item 11>

<item 12>
Heisman curse
The Heisman curse is a term coined to reference a two-part assertion of a negative future for the winning player of the Heisman Trophy.

 The "curse" supposes that any college football player who wins the Heisman plays on a team that will likely lose its subsequent bowl game.

 The trend of post-award failure has garnered the attention of the mainstream media.

 Talk of a curse in relation to bowl results was particularly prevalent from 2003 to 2008, when six Heisman Trophy winners compiled a cumulative 1–5 bowl game
record, and five of those six led number one ranked teams into the Bowl Championship Series (BCS) National Championship Game as favorites (Heisman Trophy
winners, including Reggie Bush, who gave back his Heisman Trophy, are 4–8 overall in the BCS National Championship Game and College Football Playoff National
Championship, although prior to 2009 they were 1–6).

 Additionally, the Heisman curse asserts that in most cases a Heisman winner will have either a poor career in the National Football League (NFL), or in fact
not even see such a football career at all.
</item 12>

<item 13>
Heisman curse
Although many Heisman winners have not enjoyed success at the professional level, including players like Matt Leinart, Andre Ware, Jason White, Rashaan Salaam,
Eric Crouch, Ty Detmer, Troy Smith and Gino Torretta, proponents of the "curse" rarely cite highly successful players such as Barry Sanders, Charles Woodson,
Eddie George, Tim Brown, Bo Jackson, Marcus Allen, Earl Campbell, and Tony Dorsett among the notables.
</item 13>

<item 14>
Damon Allen
Damon Allen (born July 29, 1963) is a former professional quarterback who played in the Canadian Football League.

 He is currently second in all-time professional football passing yards and second in all-time CFL passing yards after he was surpassed for first place by the
Montréal Alouettes' Anthony Calvillo on October 10, 2011.

 He is pro-football's combined passing & rushing leader with a total of 84,301 yards.

 Allen retired as professional football's all-time leading passer with 72,381 passing yards after he surpassed Warren Moon's total of 70,553 yards (in both the
CFL and NFL combined) on September 4, 2006 in the annual Labour Day Classic.

 He also retired in third place in all-time CFL rushing yards with 11,920 yards, behind Mike Pringle and George Reed.

 The 2007 season marked Allen's twenty-third season in the CFL and he officially announced his retirement on May 28, 2008 at age 44.

 Allen is the younger brother of Pro Football Hall of Famer Marcus Allen.
</item 14>

<item 15>
Charlie Ward
Charlie Ward Jr. (born October 12, 1970) is a retired American professional NBA basketball player, college football Heisman Trophy winner, Davey O'Brien Award
winner and a Major League Baseball draftee.

 Despite his NCAA football success, Ward was one of the very few players who won a Heisman trophy but was not drafted in the NFL draft.

 He won the College Football National Championship with the Florida State University Seminoles.

 Ward played several years with the New York Knicks and started in the NBA Finals.

 He was inducted in the College Football Hall of Fame in 2006.

 An avid tennis player, Ward also displayed his skills at the Arthur Ashe Tennis Tournament in 1994.
</item 15>

<item 16>
Paul Hornung
Paul Vernon Hornung (born December 23, 1935), nicknamed "The Golden Boy", is a former professional American football player, a Hall of Fame running back for the
Green Bay Packers of the National Football League (NFL) from 1957 to 1966, winning four NFL titles and the first Super Bowl.

 He is the first in pro football history to win the Heisman Trophy, be selected as the first overall selection in the NFL Draft, win the NFL most valuable
player award, and be inducted into both the professional and college football halls of fame.
</item 16>

<item 17>
Dolph Pulliam
Adolphus "Dolph" Pulliam (born March 14, 1946 in West Point, Mississippi) is a former American basketball player.

 He played collegiately at Drake University.

 He was named to Drake University's All-Century basketball team.

 He helped lead the Drake men's basketball team to the 1969 Final Four and a third-place finish.

 On 7 February 2009, Drake University retired Pulliam's #5 jersey that he wore for the Bulldogs.
</item 17>

<item 18>
1906 Alabama Crimson White football team
The 1906 Alabama Crimson White football team (variously "Alabama", "UA" or "Bama") represented the University of Alabama in the 1906 Southern Intercollegiate
Athletic Association football season.

 It was Alabama's 14th overall and 11th season as a member of the Southern Intercollegiate Athletic Association (SIAA).

 The team was led by head coach J. W. H. Pollard, in his first year, and played their home games at both the University of Alabama Quad in Tuscaloosa and the
Birmingham Fairgrounds in Birmingham, Alabama.

 They finished the season with a record of five wins and one loss (5–1 overall, 3–1 in the SIAA).
</item 18>

<item 19>
Johnny Bright
Johnny D. Bright (June 11, 1930 – December 14, 1983) was a professional Canadian football player in the Canadian Football League.

 He played college football at Drake University.

 He is a member of the Canadian Football Hall of Fame, the National Football Foundation's College Football Hall of Fame, the Missouri Valley Conference Hall of
Fame, the Edmonton Eskimos Wall of Honour, the Alberta Sports Hall of Fame, and the "Des Moines Register's" Iowa Sports Hall of Fame.
</item 19>

<item 20>
1976 NCAA Division I football season
The 1976 NCAA Division I football season ended with a championship for the Panthers of the University of Pittsburgh.

 Led by head coach Johnny Majors (voted the AFCA Coach of the Year), the Pitt Panthers brought a college football championship to the home of the defending pro
football champions, the Steelers.

 Pitt also had the Heisman Trophy winner, Tony Dorsett; the Panthers had been ranked ninth in the preseason AP poll.
</item 20>
=== END ITEM id=e825acdcf211b656 ===

=== ITEM id=9327d0138142ff13 ===
Gold sentences and facts:
Sentence 0: The Super Bowl LI Halftime show took place on February 5 , 2017 , at NRG Stadium in Houston , Texas as part of Super Bowl LI . The show was headlined by Lady Gaga , who performed a medley of her songs , including newer material from her most recent studio album Joanne .
  Fact 0.0: The Super Bowl LI Halftime show took place on February 5, 2017.
  Fact 0.1: The Super Bowl LI Halftime show took place at NRG Stadium in Houston, Texas.
  Fact 0.2: The Super Bowl LI Halftime show took place as part of Super Bowl LI.
  Fact 0.3: The Super Bowl LI Halftime show was headlined by Lady Gaga.
  Fact 0.4: Lady Gaga performed a medley of her songs at the Super Bowl LI Halftime show.
  Fact 0.5: The medley included newer material from Lady Gaga's most recent studio album, Joanne.

Retrieved items:
<item 1>
Super Bowl LI halftime show
Billboard . Archived from the original on February 6 , 2017 . Retrieved February 5 , 2017 . Jump up ^ `` Super Bowl LI Halftime Show Credits And Staff '' . Live
Design . Archived from the original on February 21 , 2017 . Retrieved February 21 , 2017 . External links ( edit ) Wikimedia Commons has media related to Super
Bowl LI halftime show . Do n't Worry About What ' Joanne ' Songs Lady Gaga Is Gonna Perform at the Super Bowl Billboard Super Bowl LI Halftime Show 2017 Staging
Technical Drawings Live Design Super Bowl LI Halftime Show Set Drawings Live Design Will Lady Gaga 's Drones Win a Lion ?
</item 1>

<item 2>
Super Bowl LI halftime show
George Clayton Lead Tech : Robb Minnotte Tech : Matt Geneczko , Jeff Anderson Network Designer : Chris Conti Lead Spot Op : Tim Altman , George Sennerfelder ,
John Washburton Lead Spot Tech : Quinn Smith Assistant Lighting Director : Megan Seibel Fiber Tech : Alex Ward Art design team Art Directors : Shelley Rodgers ,
Lindsey Breslauer Set and CAD Designers : Maria Maria Garcia , Bruno Oliveira , Evan Alexander , Assistant Art Director : Lucas Ingram Stage video and
projection crew LED Technicians : Gary Madura , Luke Pilato , Rod Silhanek , Michael Spencer Media Server Operator : Jason Rudolph Media Server Technician : Tim
Nauss Intel Shooting Star drone team Lead Technical Engineer : Daniel Gurden Software Development Engineer ( Programmer ) : Tobias Gurden General Manager of
Drone Light Shows : Natalie Cheung Project Manager : Madeline Ong Pilot In Command : Clay Coleman , Pilot In Command Hardware Engineer : Tobi Lang All Access
Staging & Productions crew All Access Staging Supervisor : Tim Fallon Project Manager : Tommy Rose Manufacturing Design : Erik Eastland Automation Technician
and Fabrication Lead : Fidel Garza Head Carpenter : Roger Cabot Staging Technicians : Kyle Duarte , Jesus Arroyo ,
</item 2>

<item 3>
Super Bowl LI halftime show
Super Bowl LI halftime show - wikipedia Super Bowl LI halftime show Jump to : navigation , search Super Bowl LI halftime show Date February 5 , 2017 Location
Houston , Texas Venue NRG Stadium Headliner Lady Gaga Sponsor Pepsi Director Hamish Hamilton Producer Ricky Kirshner Super Bowl halftime show chronology 50 (
2016 ) LI ( 2017 ) LII ( 2018 ) The Super Bowl LI Halftime show took place on February 5 , 2017 , at NRG Stadium in Houston , Texas as part of Super Bowl LI .
The show was headlined by Lady Gaga , who performed a medley of her songs , including newer material from her most recent studio album Joanne . Gaga 's
performance was critically acclaimed , with media outlets praising the show for demonstrating her artistic and musical qualities , and some arguing that it
ranked among the top Super Bowl halftime performances in history . The show was also noted for its acknowledgment of the LGBT community , the use of a swarm of
lighting - equipped drones for a pre-recorded intro scene , and its perceived political undertones .
</item 3>

<item 4>
Super Bowl LI halftime show
Retrieved October 1 , 2016 . Jump up ^ Halperin , Shirley ( September 29 , 2016 ) . `` It 's Official : Lady Gaga to Headline 2017 Super Bowl Halftime Show '' .
The Hollywood Reporter . Retrieved November 8 , 2016 . ^ Jump up to : Atkinson , Katie ( February 5 , 2017 ) . `` Super Bowl Halftime Will Be ' Uniquely Lady
Gaga ' : Pepsi Execs Promise ' One of the Greatest Halftime Shows Ever ' '' . Billboard . Archived from the original on February 21 , 2017 . Retrieved February
16 , 2017 . Jump up ^ Feeney , Nolan ( October 21 , 2016 ) . `` Lady Gaga : Joanne sealed my Super Bowl halftime show deal '' . Entertainment Weekly . Archived
from the original on November 23 , 2016 . Retrieved November 10 , 2016 . ^ Jump up to : Fisher , Kendall ( January 31 , 2017 ) .
</item 4>

<item 5>
Super Bowl LI halftime show
All the songs performed received significant spin boosts . This was a difference from the previous halftime shows , when Coldplay was up by 225 % , Bruno Mars
by 62 % , and Beyoncé up 60 % . After the final tabulation , Gaga sold over 410,000 digital song downloads in total for the tracking week of February 9 , 2017 ,
an increase of 1,850 % . `` Million Reasons '' re-entered the Billboard Hot 100 at number four becoming Gaga 's 14th top - ten single . It also reached the top
of the Digital Songs chart with 149,000 downloads . Other songs entering the Digital Songs chart were `` Born This Way '' ( 41,000 , number seven ) , `` Bad
Romance '' ( 39,000 , number nine ) `` Poker Face '' ( 34,000 , number fourteen ) , `` Just Dance '' ( 25,000 , number 26 ) and `` Telephone '' ( 20,000 ,
number 39 ) . Gaga 's streaming activity increased by 196 % to 41.8 million streams , led by `` Million Reasons '' with 3.9 million plays .
</item 5>

<item 6>
Super Bowl LI halftime show
Rolling Stone . August 14 , 2016 . Archived from the original on November 9 , 2016 . Retrieved November 7 , 2016 . Jump up ^ Iasimone , Ashlee ( August 14 ,
2016 ) . `` Adele Did Not Get Super Bowl Halftime Show Offer , Says NFL and Pepsi '' . Billboard . Archived from the original on November 9 , 2016 . Retrieved
November 8 , 2016 . Jump up ^ Halperin , Shirley ( September 13 , 2016 ) . `` Lady Gaga In Talks to Play Super Bowl Halftime Show : Sources '' . Billboard .
Archived from the original on November 15 , 2016 . Retrieved November 8 , 2016 . Jump up ^ Coscarelli , Joe ( September 29 , 2016 ) . `` Lady Gaga to Headline
Super Bowl Halftime Show '' . The New York Times . Archived from the original on October 3 , 2016 . Retrieved October 1 , 2016 .
</item 6>

<item 7>
Super Bowl LI halftime show
Gaga joined them wearing a football inspired costume and performed the track . As fireworks erupted heralding the end of the show , Gaga reached the edge of the
stage , shouted `` Super Bowl 51 '' , dropped her microphone , and jumped off stage catching a football . Background ( edit ) Gaga after performing the US
national anthem at the Super Bowl 50 on February 7 , 2016 Around August 2016 , media started reporting that singer Adele was in discussion with the National
Football League ( NFL ) to perform at the Super Bowl LI halftime show , to be held on February 5 , 2017 , at Houston 's NRG Stadium ; the show was sponsored by
Pepsi Zero Sugar . A representative from the NFL said that `` organisers are doing absolutely everything they can to try to persuade her to sign up '' . During
her Adele Live 2016 concert tour at Los Angeles , Adele clarified that although she had been offered to perform by the NFL , she had declined since she did not
believe herself to be suitable for the halftime show . The NFL also explained that they had not signed any musician till then and were still in discussion with
several artists .
</item 7>

<item 8>
Super Bowl LI halftime show
Gaga then dove from the rooftop as the drones behind formed the design of the US flag . The singer came down and stood on a tall pillar across the stage , and
started singing `` Poker Face '' as fireworks emitted behind her . After the first verse and chorus , Gaga , who was attached to a harness , bounced from the
pillar to the main stage , and was joined by her dancers to sing `` Born This Way '' , including the track 's intermediate spoken verse . As the performance
ended , Gaga headed towards one corner of the stage inside a star shaped structure , and sang `` Telephone '' . She was carried by a dancer to the main stage
where she held a keytar and sang `` Just Dance '' . The singer proceeded to the grounds from the stage as the song completed . She reached a podium with a piano
, and started singing `` Million Reasons '' . The audience present on the field drifted off in different directions holding the light sticks in their hands .
Continuing the song , she came down from the stage and hugged members of the audience . For the finale of `` Bad Romance '' a team of white - clad dancers
strutted across the main stage .
</item 8>

<item 9>
Super Bowl LI halftime show
It was also the most nominations received by a halftime show at the Emmy Awards . Commercial reception ( edit ) Gaga performing `` Poker Face '' , after
descending from the roof of the NRG Stadium in a harness . The Super Bowl LI halftime show was seen by 117.5 million television viewers in the United States ,
making it the second-most - watched halftime show behind Katy Perry 's ( 2015 ) . For the fourth year in a row , the viewership was higher than the game which
was viewed by an audience of 111.3 million . A total of 5.1 million tweets were made regarding Gaga 's performance , including 2.2 million during the actual
show , which made her the most tweeted about entertainer in the show 's history . According to statistics presented by Billboard , the most tweeted moment was
captured when the show ended , followed by when Gaga waved at her parents from the stage , and finally when the singer descended from the NRG Stadium roof in a
harness . The set list was also included in the most tweets tabulation with `` Bad Romance '' getting the highest number of tweets .
</item 9>

<item 10>
Super Bowl LI halftime show
In the meantime , singer Lady Gaga had announced that she would be releasing her fifth studio album , Joanne , in October 2016 . Billboard reported that the NFL
was discussing with the singer , based on her performance of the national anthem at the previous Super Bowl . On September 29 , 2016 , Gaga finally confirmed on
her Instagram account that she would be performing at the halftime show . Fox Sports president and executive producer of the show , John Entz , confirmed Gaga
's involvement adding `` ( She ) is one of the most electric performers of our generation , and we could n't be happier with the choice to have her headline the
Super Bowl LI Halftime Show ... It is going to be an incredible night . '' According to Emma Quigley , Pepsi 's North American head of music , and Justin Toman
, Pepsi sports marketing director , choosing Gaga to headline the show made sense based on her previous output and musical endeavors . They considered various
parameters -- social media followers , record sales , trending topic -- and then shortlisted her .
</item 10>

<item 11>
Super Bowl LI halftime show
Set list ( edit ) The final performance of the show , `` Bad Romance '' The following songs were performed during the halftime show : `` God Bless America '' /
`` This Land Is Your Land '' ( pre-recorded intro ) `` Poker Face '' `` Born This Way '' `` Telephone '' `` Just Dance '' `` Million Reasons '' `` Bad Romance
'' Set list adapted from Billboard . Personnel ( edit ) Credits and personnel adapted from the listing available at Live Design website . Main performer Lady
Gaga Creative personnel Executive Producer : Ricky Kirshner Director : Hamish Hamilton Production Designer : Bruce Rodgers , Tribe Inc . Co-Production Designer
: LeRoy Bennett Lighting Designer : Bob Barnhart , 22 Degrees Vendors Set and Staging Fabrication : All Access Pyro and Effects : Strictly FX On - field cast
LED batons : Glow Motion Technologies Lighting Equipment Supplier : PRG LED Systems : VER Sound Equipment Provider : ATK Lighting crew Lighting Directors : Pete
Radice , David Grill , Jason Rudolph Gaffer : Tony Ward Best Boy : David Serralles , Kieth Berkes , Dean Brown , Joe Faretta , George Clayton Lead Tech : Robb
Minnotte Tech : Matt Geneczko ,
</item 11>

<item 12>
Super Bowl LI halftime show
In December 2016 , Gaga launched the `` Guest of Honor '' contest along with Pepsi and the NFL , which would enable her fans to win an opportunity to see the
halftime show from the sidelines of the stage . The singer uploaded a video titled `` Fanifesto '' , talking about the power of fandom , and explained that one
has to upload a 15 -- 60 second video on Instagram or Twitter with the hashtags # GOHContest and # PepsiHalftime by December 15 , professing their fandom for
Gaga . Colin Stutz from Billboard revealed that Gaga would not be accompanied by any guest musicians for the show , which was a deviation from the shows of the
past few years . Pepsi confirmed in a press release that a ten - second countdown would precede Gaga 's performance , where a lead - in featuring jazz singer
Tony Bennett would be shown , produced by Creator 's Studio . Gaga confirmed planning to sing atop the dome of NRG Stadium , the idea given to her by her sister
Natali Germanotta . Her team were worried about the safety hazards associated with the stunt , although Gaga continued to pursue it .
</item 12>

<item 13>
Super Bowl LI halftime show
Retrieved February 20 , 2017 . Jump up ^ `` Houston Skylight Lights Super Bowl Sky With Claypaky Supersharpy Array '' . Live Design . February 5 , 2017 .
Archived from the original on February 21 , 2017 . Retrieved February 20 , 2017 . ^ Jump up to : Liptak , Andrew ; McCormick , Rich ( February 6 , 2017 ) . ``
The Super Bowl halftime show drones were n't flying live '' . The Verge . Archived from the original on February 6 , 2017 . Retrieved February 6 , 2017 . Jump
up ^ `` Intel Drones Light Up Lady Gaga Performance During Pepsi Zero Sugar Super Bowl LI Halftime Show '' ( Press release ) . Business Wire . February 6 , 2017
. Archived from the original on February 7 , 2017 . Retrieved February 6 , 2017 . ^ Jump up to : Barrett , Brian ( February 6 , 2017 ) . `` Lady Gaga 's
Halftime Show Drones Have a Bright Future '' .
</item 13>

<item 14>
Super Bowl LI halftime show
Martens and Vera Wang made it a point . Multimedia ( edit ) During `` Million Reasons '' a field cast used Glow Motion LED Batons , creating a three -
dimensional moving pixels show . The production work on the show was done by designers Bruce Rodgers of Tribe Inc. and LeRoy Bennett , and lighting designer Bob
Barnhart of 22 Degrees . The stage was created by All Access Staging & Productions , who had also created previous Super Bowl halftime stages . Key features of
the stage consisted of a main platform , two towers , three star - shaped side stages , a piano dome and a stage lift . The towers were around 30 feet ( 9.1 m )
tall and could be carried by carts to the field for set - up . All Access had only 4.5 weeks to create the whole piece with the main stage itself , and required
17 trucks for storage and transport . The show utilized LED system from Verrents and sound by ATK Audio tek . Around 5,000 LED lights were embedded in the stage
, which was a record number . Special effects group Strictly FX was behind all the pyrotechnics .
</item 14>

<item 15>
Super Bowl LI halftime show
Barnhart recalled that `` ( the ) show was a little more complicated this year , due to the amount of scenery that we normally do n't have on a halftime show ''
, but it was better since there were no video backdrops . All around the roof of NRG Stadium , an array of 36 Clay Paky Sharpy fixtures were added , which lit
the Houston night skyline with light beams . Barnhart also arranged a backlight array fixture , using Philips Vari - Lite VL4000 and PRG Best Boy . LED tape was
used around the main production area . They were controlled by the lighting team and could light the stage from afar . Director Hamish Hamilton and his crew
devised their own way of capturing and transmitting the show for the live audience . Drones ( edit ) See also : Quadcopter § Art For performing on top of NRG
Stadium , Gaga was accompanied by a fleet of 300 synchronized , LED - equipped `` Shooting Star '' quadcopter drones provided by Intel , which formed an image
of the American flag behind the singer . It marked the first time that the drones had been used as part of a television broadcast .
</item 15>

<item 16>
Super Bowl LI halftime show
Live Design . Archived from the original on February 21 , 2017 . Retrieved February 20 , 2017 . Jump up ^ Orne , Neil ( February 6 , 2017 ) . `` Nashville
company played huge role in Super Bowl halftime show '' . WKRN - TV . Archived from the original on February 21 , 2017 . Retrieved February 20 , 2017 . Jump up
^ Sandberg , Marian ( February 5 , 2017 ) . `` Super Bowl LI Halftime Show 2017 Lighting Network System '' . Live Design . Archived from the original on
February 21 , 2017 . Retrieved February 20 , 2017 . ^ Jump up to : Lampert - Greaux , Ellen ( February 5 , 2017 ) . `` Bob Barnhart On The Super Bowl LI
Halftime Show '' . Live Design . Archived from the original on February 15 , 2017 . Retrieved February 20 , 2017 .
</item 16>

<item 17>
Super Bowl LI halftime show
Jesus Arroyo , Arturo Martinez , Jeff Haas , Anthony Pozos , Micky Dymond , Staging Technician / Fabricator : Julio Roch LED Technicians : Zack Eastland , Blake
Chandler See also ( edit ) 2017 in American music 2017 in American television References ( edit ) Jump up ^ Nelson , Jeff ( October 4 , 2016 ) . `` Lady Gaga
Hopes to Deliver ' Powerful ' Super Bowl Halftime Show Like Greats Michael Jackson , Bruce Springsteen '' . People . Archived from the original on November 9 ,
2016 . Retrieved November 9 , 2016 . Jump up ^ Wooton , Dan ( August 8 , 2016 ) . `` Adele set to perform at the Super Bowl show as ' desperate ' chiefs bid to
land Brit star '' . The Sun . Archived from the original on November 9 , 2016 . Retrieved November 8 , 2016 . Jump up ^ `` Adele Reveals She Turned Down Super
Bowl 51 Halftime Gig '' . Rolling Stone . August 14 , 2016 .
</item 17>

<item 18>
Super Bowl LI halftime show
With 117.5 million television viewers , the Super Bowl LI halftime show was the second most - watched Super Bowl halftime show behind Katy Perry 's and had
higher average viewership than the game itself . Contents ( hide ) 1 Synopsis 2 Background 3 Development 3.1 Conception 3.2 Rehearsals 3.3 Fashion 3.4
Multimedia 3.5 Drones 4 Critical response 5 Commercial reception 6 Set list 7 Personnel 8 See also 9 References 10 External links Synopsis ( edit ) NRG Stadium
, where the Super Bowl LI and the halftime show took place The halftime show started on the roof of NRG Stadium . Gaga started singing `` God Bless America ''
as drones swarm behind her emitting red , blue and white color . She then sang Woody Guthrie 's `` This Land Is Your Land '' , followed by the ending of the
Pledge of Allegiance : `` One nation under God , indivisible , with liberty and justice for all '' . Gaga then dove from the rooftop as the drones behind formed
the design of the US flag .
</item 18>

<item 19>
Super Bowl LI halftime show
Retrieved February 21 , 2017 . Jump up ^ Grechko , Irina ( February 6 , 2017 ) . `` Lady Gaga 's Super Bowl Look Was Fire '' . Nylon . Archived from the
original on February 21 , 2017 . Retrieved February 21 , 2017 . Jump up ^ Friedman , Vanessa ( February 6 , 2017 ) . `` Lady Gaga , in Versace , Sends a Sparkly
Super Bowl Message '' . The New York Times . Retrieved February 23 , 2017 . ^ Jump up to : `` Behind the Build : Super Bowl LI halftime show '' . All Access Inc
. February 21 , 2017 . Archived from the original on February 24 , 2017 . Retrieved February 23 , 2017 . ^ Jump up to : Sandberg , Marian ( February 5 , 2017 )
. `` Bruce Rodgers On Super Bowl LI 2017 Halftime Show Design Renderings '' . Live Design . Archived from the original on February 21 , 2017 .
</item 19>

<item 20>
Super Bowl LI halftime show
Toman also took into account the total time it usually takes for the show -- seven minutes for set up , 12 minutes for the main show , and another seven minutes
to dismantle -- and believed the singer could deliver `` power , punch , performance , singing , lights '' within that time frame . Pepsi sponsored the halftime
show for the fifth - consecutive year . Development ( edit ) Conception ( edit ) A long shot view of the stage during the performance of `` Just Dance '' in the
halftime show In October 2016 , Gaga told Entertainment Weekly she wanted to give `` the best show for the football fans , the ones that are watching at home ''
. Although indecisive about the set list , the singer wanted to play a mixture of her past and recent songs . She also confirmed that the NFL had heard Joanne
before its release , and decided to offer the halftime performance slot . Inspiration came from previous halftime show performances by Michael Jackson , Diana
Ross , and Bruce Springsteen , with Gaga remarking that she loved `` all the ( past shows ) '' .
</item 20>
=== END ITEM id=9327d0138142ff13 ===

=== ITEM id=cb594eb4d208b378 ===
Gold sentences and facts:
Sentence 0: In healthy adults , there are two normal heart sounds , often described as a lub and a dub ( or dup ) , that occur in sequence with each heartbeat . These are the first heart sound ( S ) and second heart sound ( S ) , produced by the closing of the atrioventricular valves and semilunar valves , respectively . In addition to these normal sounds , a variety of other sounds may be present including heart murmurs , adventitious sounds , and gallop rhythms S and S .
  Fact 0.0: In healthy adults there are two normal heart sounds.
  Fact 0.1: The two normal heart sounds are often described as a lub and a dub (or dup).
  Fact 0.2: The two normal heart sounds occur in sequence with each heartbeat.
  Fact 0.3: The first heart sound (S) is produced by the closing of the atrioventricular valves.
  Fact 0.4: The second heart sound (S) is produced by the closing of the semilunar valves.
  Fact 0.5: The closing of the atrioventricular valves and the semilunar valves produces the first and second heart sounds, respectively.
  Fact 0.6: In addition to the normal sounds, a variety of other sounds may be present.
  Fact 0.7: The other sounds that may be present include heart murmurs, adventitious sounds, and gallop rhythms labeled S and S.

Retrieved items:
<item 1>
Heart sounds
The sudden tensing of the chordae tendineae and the squeezing of the ventricles against closed semilunar valves , sends blood rushing back toward the atria ,
and the parachute - like valves catch the rush of blood in their leaflets causing the valve to snap shut . The S1 sound results from reverberation within the
blood associated with the sudden block of flow reversal by the valves . The delay of T1 even more than normally causes the split S1 which is heard in a right
bundle branch blockage . The second heart sound , or S , forms the `` dub '' of `` lub - dub '' and is composed of components A ( aortic valve closure ) and P (
pulmonary valve closure ) . Normally A precedes P especially during inspiration where a split of S can be heard . It is caused by the closure of the semilunar
valves ( the aortic valve and pulmonary valve ) at the end of ventricular systole and the beginning of ventricular diastole . As the left ventricle empties ,
its pressure falls below the pressure in the aorta .
</item 1>

<item 2>
Heart sounds
Normally M precedes T slightly . It is caused by the closure of the atrioventricular valves , i.e. tricuspid and mitral ( bicuspid ) , at the beginning of
ventricular contraction , or systole . When the ventricles begin to contract , so do the papillary muscles in each ventricle . The papillary muscles are
attached to the cusps or leaflets of the tricuspid and mitral valves via chordae tendineae ( heart strings ) . When the papillary muscles contract , the chordae
tendineae become tense and thereby prevent the backflow of blood into the lower pressure environment of the atria . The chordae tendineae act a bit like the
strings on a parachute , and allow the leaflets of the valve to balloon up into the atria slightly , but not so much as to evert the cusp edges and allow back
flow of blood . It is the pressure created from ventricular contraction that closes the valve , not the papillary muscles themselves . The contraction of the
ventricle begins just prior to AV valves closing and prior to the semilunar valves opening .
</item 2>

<item 3>
Heart sounds
Murmurs may be physiological ( benign ) or pathological ( abnormal ) . Abnormal murmurs can be caused by stenosis restricting the opening of a heart valve ,
resulting in turbulence as blood flows through it . Abnormal murmurs may also occur with valvular insufficiency ( regurgitation ) , which allows backflow of
blood when the incompetent valve closes with only partial effectiveness . Different murmurs are audible in different parts of the cardiac cycle , depending on
the cause of the murmur . Contents ( hide ) 1 Primary heart sounds 2 Extra heart sounds 3 Murmurs 3.1 Effects of breathing 3.2 Interventions that change murmurs
4 Other abnormal sounds 5 Surface anatomy 6 Recording heart sounds 7 See also 8 Notes and references 9 External links Primary heart sounds ( edit ) Normal heart
sounds are associated with heart valves closing : S ( edit ) The first heart sound , or S , forms the `` lub '' of `` lub - dub '' and is composed of components
M ( mitral valve closure ) and T ( tricuspid valve closure ) . Normally M precedes T slightly .
</item 3>

<item 4>
Heart sounds
This is a characteristic scratching , creaking , high - pitched sound emanating from the rubbing of both layers of inflamed pericardium . It is the loudest in
systole , but can often be heard at the beginning and at the end of diastole . It is very dependent on body position and breathing , and changes from hour to
hour . Surface anatomy ( edit ) The aortic area , pulmonic area , tricuspid area and mitral area are areas on the surface of the chest where the heart is
auscultated . Heart sounds result from reverberation within the blood associated with the sudden block of flow reversal by the valves closing . Because of this
, auscultation to determine function of a valve is usually not performed at the position of the valve , but at the position to where the sound waves reverberate
.
</item 4>

<item 5>
Heart sounds
Aortic blood flow quickly reverses back toward the left ventricle , catching the pocket - like cusps of the aortic valve , and is stopped by aortic valve
closure . Similarly , as the pressure in the right ventricle falls below the pressure in the pulmonary artery , the pulmonary valve closes . The S sound results
from reverberation within the blood associated with the sudden block of flow reversal . Splitting of S2 , also known as physiological split , normally occurs
during inhalation because the decrease in intrathoracic pressure increases the time needed for pulmonary pressure to exceed that of the right ventricular
pressure . A widely split S2 can be associated with several different cardiovascular conditions , including left bundle branch block , pulmonary stenosis , and
atrial septal defect . Extra heart sounds ( edit ) The rarer extra heart sounds form gallop rhythms and are heard in both normal and abnormal situations .
</item 5>

<item 6>
Heart sounds
The reason the third heart sound does not occur until the middle third of diastole is probably that during the early part of diastole , the ventricles are not
filled sufficiently to create enough tension for reverberation . It may also be a result of tensing of the chordae tendineae during rapid filling and expansion
of the ventricle . In other words , an S3 heart sound indicates increased volume of blood within the ventricle . An S3 heart sound is best heard with the bell -
side of the stethoscope ( used for lower frequency sounds ) . A left - sided S3 is best heard in the left lateral decubitus position and at the apex of the
heart , which is normally located in the 5th left intercostal space at the midclavicular line . A right - sided S3 is best heard at the lower - left sternal
border . The way to distinguish between a left and right - sided S3 is to observe whether it increases in intensity with inhalation or exhalation . A right -
sided S3 will increase on inhalation , while a left - sided S3 will increase on exhalation .
</item 6>

<item 7>
Heart sounds
Therefore , left - sided murmurs generally decrease in intensity during inhalation . Increasing venous blood return to the right side of the heart by raising a
patient 's legs to a 45 - degree while lying supine produces similar effect which occurs during inhalation . Inhalation can also produce a non-pathological
split S2 which will be heard upon auscultation . With exhalation , the opposite haemodynamic changes occur : left - sided murmurs generally increase in
intensity with exhalation . Interventions that change murmurs ( edit ) Main article : Heart murmur There are a number of interventions that can be performed
that alter the intensity and characteristics of abnormal heart sounds . These interventions can differentiate the different heart sounds to more effectively
obtain a diagnosis of the cardiac anomaly that causes the heart sound . Other abnormal sounds ( edit ) Clicks -- Heart clicks are short , high - pitched sounds
that can be appreciated with modern non-invasive imaging techniques . Rubs -- The pericardial friction rub can be heard in pericarditis , an inflammation of the
pericardium , the sac surrounding the heart .
</item 7>

<item 8>
Heart sounds
Phalen maneuver ) Shoulder ( Adson 's sign ) GALS screen Neurological Mental state Mini -- mental state examination Cranial nerve examination Upper limb
neurological examination Neonatal Apgar score Ballard Maturational Assessment Gynecological Well - woman examination Vaginal examination Breast examination
Cervical motion tenderness Assessment and plan Medical diagnosis Differential diagnosis Symptoms and signs relating to the cardiovascular system ( R00 -- R03 ,
785 ) Chest pain Referred pain Angina Aerophagia Auscultation Heart sounds Split S2 S3 S4 Gallop rhythm Heart murmur Systolic Diastolic Continuous Pericardial
friction rub Heart click Bruit carotid Pulse Tachycardia Bradycardia Pulsus tardus et parvus Pulsus paradoxus doubled Pulsus bisferiens Dicrotic pulse Pulsus
bigeminus Pulsus alternans Pulse deficit Vascular disease Gangrene Other Palpitations Apex beat Cœur en sabot Jugular venous pressure Cannon A waves Hyperaemia
Shock Cardiogenic Hypovolemic Distributive Septic Neurogenic Retrieved from `` https://en.wikipedia.org/w/index.
</item 8>

<item 9>
Heart sounds
S3 can be a normal finding in young patients but is generally pathologic over the age of 40 . The most common cause of pathologic S3 is congestive heart failure
. Main article : Fourth heart sound S4 when audible in an adult is called a presystolic gallop or atrial gallop . This gallop is produced by the sound of blood
being forced into a stiff or hypertrophic ventricle . `` ta - lub - dub '' or `` a-stiff - wall '' It is a sign of a pathologic state , usually a failing or
hypertrophic left ventricle , as in systemic hypertension , severe valvular aortic stenosis , and hypertrophic cardiomyopathy . The sound occurs just after
atrial contraction at the end of diastole and immediately before S1 , producing a rhythm sometimes referred to as the `` Tennessee '' gallop where S4 represents
the `` Ten - '' syllable . It is best heard at the cardiac apex with the patient in the left lateral decubitus position and holding his breath . The combined
presence of S3 and S4 is a quadruple gallop , also known as the `` Hello - Goodbye '' gallop .
</item 9>

<item 10>
Heart sounds
wikipedia.org/w/index.php?title=Heart_sounds&oldid=830133817 '' Categories : Cardiology Audible medical signs Symptoms and signs : Cardiac Hidden categories :
Articles with hAudio microformats Talk Contents About Wikipedia Български Català Čeština Deutsch Eesti Español Euskara فارسی 한국어 Hrvatski Bahasa Indonesia
Italiano עברית Basa Jawa Nederlands Norsk nynorsk Português Svenska ไทย 中文 12 more Edit links This page was last edited on 12 March 2018 , at 23 : 20 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 10>

<item 11>
Heart sounds
At rapid heart rates , S3 and S4 may merge to produce a summation gallop , sometimes referred to as S7 . Atrial contraction must be present for production of an
S4 . It is absent in atrial fibrillation and in other rhythms in which atrial contraction does not precede ventricular contraction . Murmurs ( edit )
Auscultogram from normal and abnormal heart sounds . Heart murmurs are produced as a result of turbulent flow of blood strong enough to produce audible noise .
They are usually heard as a whooshing sound . The term murmur only refers to a sound believed to originate within blood flow through or near the heart ; rapid
blood velocity is necessary to produce a murmur . Most heart problems do not produce any murmur and most valve problems also do not produce an audible murmur .
Murmurs can be heard in many situations in adults without major congenital heart abnormalities : Regurgitation through the mitral valve is by far the most
commonly heard murmur , producing a pansystolic / holosystolic murmur which is sometimes fairly loud to a practiced ear , even though the volume of regurgitant
blood flow may be quite small .
</item 11>

<item 12>
Heart sounds arise mainly from turbulent blood flow and valve closure, assessed by auscultation. S1 (“lub”) marks mitral and tricuspid closure at systole’s
start; S2 (“dub”) marks aortic and pulmonary closure at systole’s end. S2 normally splits with inhalation. S3 may be normal in youth but later suggest heart
failure or volume overload; S4 usually indicates a stiff ventricle. Murmurs reflect turbulent flow and may be benign
</item 12>

<item 13>
Heart sounds
Main article : Third heart sound Rarely , there may be a third heart sound also called a protodiastolic gallop , ventricular gallop , or informally the ``
Kentucky '' gallop as an onomatopoeic reference to the rhythm and stress of S1 followed by S2 and S3 together ( S1 = Ken ; S2 = tuck ; S3 = y ) . `` lub - dub -
ta '' or `` slosh - ing - in '' If new , indicates heart failure or volume overload . It occurs at the beginning of diastole after S2 and is lower in pitch than
S1 or S2 as it is not of valvular origin . The third heart sound is benign in youth , some trained athletes , and sometimes in pregnancy but if it re-emerges
later in life it may signal cardiac problems , such as a failing left ventricle as in dilated congestive heart failure ( CHF ) . S3 is thought to be caused by
the oscillation of blood back and forth between the walls of the ventricles initiated by blood rushing in from the atria .
</item 13>

<item 14>
Heart sounds
Other audible murmurs are associated with abnormal openings between the left ventricle and right heart or from the aortic or pulmonary arteries back into a
lower pressure heart chamber . Gradations of Murmurs ( Defined based on use of an acoustic , not a high - fidelity amplified electronic stethoscope ) Grade
Description Grade 1 Very faint , heard only after listener has `` tuned in '' ; may not be heard in all positions . Only heard if the patient `` bears down ''
or performs the Valsalva maneuver . Grade 2 Quiet , but heard immediately after placing the stethoscope on the chest . Grade 3 Moderately loud . Grade 4 Loud ,
with palpable thrill ( a tremor or vibration felt on palpation ) Grade 5 Very loud , with thrill . May be heard when stethoscope is partly off the chest . Grade
6 Very loud , with thrill . May be heard with stethoscope entirely off the chest . Though several different cardiac conditions can cause heart murmurs , the
murmurs can change markedly with the severity of the cardiac disease .
</item 14>

<item 15>
Heart sounds
Heart sounds - wikipedia Heart sounds Jump to : navigation , search Normal heart sounds Normal heart sounds as heard with a stethoscope Problems playing this
file ? See media help . 72 BPM Heart sound Front of thorax , showing surface relations of bones , lungs ( purple ) , pleura ( blue ) , and heart ( red outline )
. The locations of best auscultation for each heart valve are labeled with `` M '' , `` T '' , `` A '' , and `` P '' . First heart sound : caused by
atrioventricular valves - Mitral ( M ) and Tricuspid ( T ) . Second heart sound caused by semilunar valves -- Aortic ( A ) and Pulmonary / Pulmonic ( P ) .
Diagram showing relations of opened heart to front of thoracic wall . Ant . Anterior segment of tricuspid valve . A O. Aorta . A.P. Anterior papillary muscle .
In . Innominate artery . L.C.C. Left common carotid artery . L.S. Left subclavian artery . L.V. Left ventricle . P.A. Pulmonary artery .
</item 15>

<item 16>
Heart sounds
Yet , though obvious using echocardiography visualization , probably about 20 % of cases of mitral regurgitation do not produce an audible murmur . Stenosis of
the aortic valve is typically the next most common heart murmur , a systolic ejection murmur . This is more common in older adults or in those individuals
having a two - leaflet , not a three - leaflet , aortic valve . Regurgitation through the aortic valve , if marked , is sometimes audible to a practiced ear
with a high quality , especially electronically amplified , stethoscope . Generally , this is a very rarely heard murmur , even though aortic valve
regurgitation is not so rare . Aortic regurgitation , though obvious using echocardiography visualization , usually does not produce an audible murmur .
Stenosis of the mitral valve , if severe , also rarely produces an audible , low frequency soft rumbling murmur , best recognized by a practiced ear using a
high quality , especially electronically amplified , stethoscope .
</item 16>

<item 17>
Heart sounds
An astute physician can sometimes diagnose cardiac conditions with some accuracy based largely on the murmur , related physical examination , and experience
with the relative frequency of different heart conditions . However , with the advent of better quality and wider availability of echocardiography and other
techniques , heart status can be recognized and quantified much more accurately than formerly possible with only a stethoscope , examination , and experience .
Another advantage to the use of the echocardiogram is that the devices can be hand held . Effects of breathing ( edit ) Inhalation decreases intrathoracic
pressure which allows more venous blood to return to the right heart ( pulling blood into the right side of the heart via a vacuum - like effect ) . Therefore ,
right - sided heart murmurs generally increase in intensity with inhalation . The decreased ( more negative ) intrathoracic pressure has an opposite effect on
the left side of the heart , making it harder for the blood to exit into circulation . Therefore , left - sided murmurs generally decrease in intensity during
inhalation .
</item 17>

<item 18>
Heart sounds
L.V. Left ventricle . P.A. Pulmonary artery . R.A. Right atrium . R.V. Right ventricle . V.S. Ventricular septum . Heart sounds are the noises generated by the
beating heart and the resultant flow of blood through it . Specifically , the sounds reflect the turbulence created when the heart valves snap shut . In cardiac
auscultation , an examiner may use a stethoscope to listen for these unique and distinct sounds that provide important auditory data regarding the condition of
the heart . In healthy adults , there are two normal heart sounds , often described as a lub and a dub ( or dup ) , that occur in sequence with each heartbeat .
These are the first heart sound ( S ) and second heart sound ( S ) , produced by the closing of the atrioventricular valves and semilunar valves , respectively
. In addition to these normal sounds , a variety of other sounds may be present including heart murmurs , adventitious sounds , and gallop rhythms S and S .
Heart murmurs are generated by turbulent flow of blood , which may occur inside or outside the heart .
</item 18>

<item 19>
Heart sounds
Aortic valve ( to aorta ) right second intercostal space upper right sternal border Pulmonary valve ( to pulmonary trunk ) left second intercostal space upper
left sternal border Erb 's point Left third intercostal space left sternal border Tricuspid valve ( to right ventricle ) left fourth , fifth intercostal spaces
lower left sternal border Mitral valve ( to left ventricle ) left fifth intercostal space left midclavicular line Recording heart sounds ( edit ) Using
electronic stethoscopes , it is possible to record heart sounds via direct output to an external recording device , such as a laptop or MP3 recorder . The same
connection can be used to listen to the previously recorded auscultation through the stethoscope headphones , allowing for more detailed study of murmurs and
other heart sounds , for general research as well as evaluation of a particular patient 's condition .
</item 19>

<item 20>
Heart sounds
See also ( edit ) Pulse Physical examination Precordial examination Benign pediatric heart murmur Iambic pentameter , a metre in poetry which follows a similar
rhythm to the human heartbeat Pulsatile tinnitus - hearing a heartbeat sound in one or both ears Notes and references ( edit ) Jump up ^
https://depts.washington.edu/physdx/heart/tech2.html Jump up ^ https://depts.washington.edu/physdx/heart/tech2.html Jump up ^ `` thrill '' . Medline Plus
Medical Dictionary . Jump up ^ Bernstein , Lenny ( 2016 - 01 - 02 ) , `` Heart doctors are listening for clues to the future of their stethoscopes '' ,
Washington Post . External links ( edit ) University of Michigan Heart Sound and Murmur Library . Auscultation Assistant . UCLA Heart Sounds - Heart Murmurs .
practicalclinicalskills.com Physiology of the cardiovascular system Heart Cardiac output Cardiac cycle Cardiac output Heart rate Stroke volume Stroke volume End
- diastolic volume End - systolic volume Afterload Preload Frank -- Starling law Cardiac function curve Venous return curve Wiggers diagram Pressure volume
diagram Ultrasound Fractional
</item 20>
=== END ITEM id=cb594eb4d208b378 ===
