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

=== ITEM id=3a2424d1b9de7812 ===
Gold sentences and facts:
Sentence 0: Manchester United Football Club is a professional football club based in Old Trafford , Greater Manchester , England , that competes in the Premier League , the top flight of English football . Nicknamed `` the Red Devils '' , the club was founded as Newton Heath LYR Football Club in 1878 , changed its name to Manchester United in 1902 and moved to its current stadium , Old Trafford , in 1910 .
  Fact 0.0: Manchester United Football Club is a professional football club.
  Fact 0.1: Manchester United Football Club is based in Old Trafford, Greater Manchester, England.
  Fact 0.2: Manchester United Football Club competes in the Premier League, the top flight of English football.
  Fact 0.3: Manchester United Football Club is nicknamed "the Red Devils".
  Fact 0.4: Manchester United Football Club was founded as Newton Heath LYR Football Club in 1878.
  Fact 0.5: Manchester United Football Club changed its name to Manchester United in 1902.
  Fact 0.6: Manchester United Football Club moved to its current stadium, Old Trafford, in 1910.

Retrieved items:
<item 1>
Manchester United F.C.
: Nacional 1989 : Milan 1990 : Milan 1991 : Red Star Belgrade 1992 : São Paulo 1993 : São Paulo 1994 : Vélez Sársfield 1995 : Ajax 1996 : Juventus 1997 :
Borussia Dortmund 1998 : Real Madrid 1999 : Manchester United 2000 : Boca Juniors 2001 : Bayern Munich 2002 : Real Madrid 2003 : Boca Juniors 2004 : Porto FIFA
Club World Cup winners 2000 : Corinthians 2005 : São Paulo 2006 : Internacional 2007 : Milan 2008 : Manchester United 2009 : Barcelona 2010 : Internazionale
2011 : Barcelona 2012 : Corinthians 2013 : Bayern Munich 2014 : Real Madrid 2015 : Barcelona 2016 : Real Madrid 2017 : Real Madrid Football in Greater
Manchester Manchester FA Clubs ( List of ) Premier League & Football League ( tiers 1 -- 4 ) Manchester City Manchester United Bolton Wanderers Bury Oldham
Athletic Rochdale Wigan Athletic None Non-League ( tiers 5 -- 11 ) 5 None 6 Curzon Ashton F.
</item 1>

<item 2>
Manchester United F.C.
The record was pushed steadily upwards before reaching its peak on 31 March 2007 , when 76,098 spectators saw Manchester United beat Blackburn Rovers 4 -- 1 ,
with just 114 seats ( 0.15 per cent of the total capacity of 76,212 ) unoccupied . In 2009 , reorganisation of the seating resulted in a reduction of capacity
by 255 to 75,957 . Manchester United has the second highest average attendance of European football clubs only behind Borussia Dortmund . Support Manchester
United is one of the most popular football clubs in the world , with one of the highest average home attendance in Europe . The club states that its worldwide
fan base includes more than 200 officially recognised branches of the Manchester United Supporters Club ( MUSC ) , in at least 24 countries . The club takes
advantage of this support through its worldwide summer tours . Accountancy firm and sports industry consultants Deloitte estimate that Manchester United has 75
million fans worldwide , while other estimates put this figure closer to 333 million .
</item 2>

<item 3>
Manchester United, nicknamed the Red Devils, was founded as Newton Heath LYR in 1878, renamed in 1902 and moved to Old Trafford in 1910. Its honours include a
record 20 league titles, 12 FA Cups and three Champions League titles. United completed English football’s first Premier League–FA Cup–Champions League treble
in 1998–99 and won the Europa League in 2016–17. The 1958 Munich air disaster killed eight
</item 3>

<item 4>
Manchester United F.C.
on BBC Sport : Club news -- Recent results and fixtures Manchester United at Sky Sports Manchester United at Premier League Manchester United Football Club
Players Managers Reserves & Academy Records & statistics Current season History 1878 -- 1945 1945 -- 1969 1969 -- 1986 1986 -- 2013 Seasons Europe Munich air
disaster Munich air disaster Busby Babes United Home stadium North Road ( 1878 -- 1893 ) Bank Street ( 1893 -- 1910 ) Old Trafford ( 1910 -- present ) Stretford
End Sir Matt Busby Way Training ground The Cliff Trafford Training Centre Players 100 + appearances 25 -- 99 appearances 1 -- 24 appearances Sir Matt Busby
Player of the Year Rivalries League record by opponent Manchester derby Liverpool rivalry Leeds United rivalry Arsenal rivalry Supporters Independent Manchester
United Supporters Association Manchester United Supporters ' Trust Red Army Media MUTV MU Radio Inside United Red Issue Red News Related articles Fergie 's
Fledglings United Trinity F.C. United of Manchester Glazer ownership Mascots 1915 British football betting scandal Railway station The Class of ' 92 Book :
Manchester United F.C. Category : Manchester United F.C. Portal
</item 4>

<item 5>
Manchester United F.C.
Nicknamed `` the Red Devils '' , the club was founded as Newton Heath LYR Football Club in 1878 , changed its name to Manchester United in 1902 and moved to its
current stadium , Old Trafford , in 1910 . Manchester United have won a record 20 League titles , 12 FA Cups , 5 League Cups and a record 21 FA Community
Shields . The club has also won three UEFA Champions Leagues , one UEFA Europa League , one UEFA Cup Winners ' Cup , one UEFA Super Cup , one Intercontinental
Cup and one FIFA Club World Cup . In 1998 -- 99 , the club became the first in the history of English football to achieve the treble of the Premier League , the
FA Cup and the UEFA Champions League . In 2016 -- 17 , by winning the UEFA Europa League , they became one of five clubs to have won all three main UEFA club
competitions . In addition , they became the only professional English club to have won every ongoing honour available to the first team that is organised by a
national or international governing body . The 1958 Munich air disaster claimed the lives of eight players .
</item 5>

<item 6>
Manchester United, founded as Newton Heath in 1878, was renamed in 1902 and has played at Old Trafford since 1910. Its history includes the Munich disaster,
Busby and Ferguson eras, the 1999 Treble and 2017 Europa League title. New Earswick is Joseph Rowntree’s affordable-housing village near York. Reading FC,
founded in 1871, won the Championship in 2006 and 2012 and reached the 2017
</item 6>

<item 7>
Manchester United F.C.
Non-League ( tiers 5 -- 11 ) 5 None 6 Curzon Ashton F.C. United of Manchester Salford City Stockport County 7 Altrincham Ashton United Stalybridge Celtic 8
Atherton Collieries Droylsden Hyde United Mossley Radcliffe Borough Ramsbottom United Trafford 9 Abbey Hey Ashton Athletic Irlam Maine Road West Didsbury &
Chorlton 10 Atherton Laburnum Rovers Chadderton Cheadle Town Daisy Hill Prestwich Heys Stockport Town 11 Ashton Town Eagley Wythenshawe Amateurs Competitions
Manchester Premier Cup Manchester Senior Cup Venues Boundary Park Bower Fold Broadhurst Park Butcher 's Arms Ground City of Manchester Stadium DW Stadium
Edgeley Park Ewen Fields Gigg Lane Macron Stadium Moss Lane Old Trafford Spotland Stadium Other topics Manchester derby Laureus World Sports Award for Team of
the Year winners 2000 : Manchester United F.C.
</item 7>

<item 8>
Manchester United F.C.
Within four years , the stadium had cover on all four sides , as well as the ability to hold approximately 50,000 spectators , some of whom could watch from the
viewing gallery atop the Main Stand . However , following Manchester United 's first league title in 1908 and the FA Cup a year later , it was decided that Bank
Street was too restrictive for Davies ' ambition ; in February 1909 , six weeks before the club 's first FA Cup title , Old Trafford was named as the home of
Manchester United , following the purchase of land for around £ 60,000 . Architect Archibald Leitch was given a budget of £ 30,000 for construction ; original
plans called for seating capacity of 100,000 , though budget constraints forced a revision to 77,000 . The building was constructed by Messrs Brameld and Smith
of Manchester . The stadium 's record attendance was registered on 25 March 1939 , when an FA Cup semi-final between Wolverhampton Wanderers and Grimsby Town
drew 76,962 spectators .
</item 8>

<item 9>
Manchester United F.C.
Kit evolution 1879 -- 1880 , 1896 -- 1902 1880 -- 1887 1887 -- 1893 1893 -- 1894 1894 -- 1896 1902 -- 1920 , 1921 -- 1922 , 1927 -- 1934 , 1934 -- 1960 , 1971
-- present 1920 -- 1921 , 1963 -- 1971 1922 -- 1927 1934 1960 -- 1963 ( 1997 -- present ) Notes ^ Since 1997 this combination is primarily used in domestic
competitions and friendlies . ^ Since 1997 this combination is primarily used in European and international competitions . Grounds Old Trafford after its
expansion completed in 2006 Newton Heath initially played on a field on North Road , close to the railway yard ; the original capacity was about 12,000 , but
club officials deemed the facilities inadequate for a club hoping to join The Football League .
</item 9>

<item 10>
The material combines a Manchester United history and 2016–17 club overview with extensive references from books, news outlets, club sources and sports
databases. Founded as Newton Heath in 1878, renamed in 1902 and based at Old Trafford since 1910, United won major honours under Matt Busby, Alex Ferguson and
José Mourinho. Key events include the 1958 Munich disaster, the 1999 Treble, later managerial changes, the 2017 Europa League win, and
</item 10>

<item 11>
Manchester United F.C.
Newton Heath 's first league match at Bank Street was played against Burnley on 1 September 1893 , when 10,000 people saw Alf Farman score a hat - trick ,
Newton Heath 's only goals in a 3 -- 2 win . The remaining stands were completed for the following league game against Nottingham Forest three weeks later . In
October 1895 , before the visit of Manchester City , the club purchased a 2,000 - capacity stand from the Broughton Rangers rugby league club , and put up
another stand on the `` reserved side '' ( as distinct from the `` popular side '' ) . However , weather restricted the attendance for the Manchester City match
to just 12,000 . When the Bank Street ground was temporarily closed by bailiffs in 1902 , club captain Harry Stafford raised enough money to pay for the club 's
next away game at Bristol City and found a temporary ground at Harpurhey for the next reserves game against Padiham . Following financial investment , new club
president John Henry Davies paid £ 500 for the erection of a new 1,000 - seat stand at Bank Street .
</item 11>

<item 12>
Manchester United F.C.
The club has the third highest social media following in the world among sports teams ( after Barcelona and Real Madrid ) , with over 71 million Facebook fans
as of September 2016 . A 2014 study showed that Manchester United had the loudest fans in the Premier League . Supporters are represented by two independent
bodies ; the Independent Manchester United Supporters ' Association ( IMUSA ) , which maintains close links to the club through the MUFC Fans Forum , and the
Manchester United Supporters ' Trust ( MUST ) . After the Glazer family 's takeover in 2005 , a group of fans formed a splinter club , F.C. United of Manchester
. The West Stand of Old Trafford -- the `` Stretford End '' -- is the home end and the traditional source of the club 's most vocal support . Rivalries Main
articles : Arsenal F.C. -- Manchester United F.C. rivalry , Manchester derby , Liverpool F.C. -- Manchester United F.C. rivalry , and Leeds United F.C. --
Manchester United F.C.
</item 12>

<item 13>
Manchester United Football Club, nicknamed the Red Devils, is a professional club based in Old Trafford, Greater Manchester. Founded in 1878 as Newton Heath LYR
F.C., it adopted its current name in 1902. The club plays in the Premier League at Old Trafford, which holds 74,994 spectators. Manchester United plc owns the
club; Joel and Avram Glazer are co-chairmen. In 2016–17, managed by José Mourinho, United finished sixth in the Premier
</item 13>

<item 14>
This is a Manchester United F.C. category page linking club seasons, Premier League clubs, competitions, Greater Manchester football, venues, and related
topics. It lists United as European Cup/Champions League winners in 1968, 1999 and 2008; UEFA Europa League winners in 2017; Cup Winners’ Cup and Super Cup
winners in 1991; Intercontinental Cup winners in 1999; and FIFA Club World Cup winners in 2008. It also records the
</item 14>

<item 15>
Manchester United F.C.
Bombing in the Second World War destroyed much of the stadium ; the central tunnel in the South Stand was all that remained of that quarter . After the war ,
the club received compensation from the War Damage Commission in the amount of £ 22,278 . While reconstruction took place , the team played its `` home '' games
at Manchester City 's Maine Road ground ; Manchester United was charged £ 5,000 per year , plus a nominal percentage of gate receipts . Later improvements
included the addition of roofs , first to the Stretford End and then to the North and East Stands . The roofs were supported by pillars that obstructed many
fans ' views , and they were eventually replaced with a cantilevered structure . The Stretford End was the last stand to receive a cantilevered roof , completed
in time for the 1993 -- 94 season . First used on 25 March 1957 and costing £ 40,000 , four 180 - foot ( 55 m ) pylons were erected , each housing 54 individual
floodlights .
</item 15>

<item 16>
Newton Heath, founded by railway workers, played its first recorded match in 1880 and entered the Football League’s First Division in 1892. Facing insolvency,
it was reorganised as Manchester United in 1902. Under Ernest Mangnall, it won its first league title in 1908 and FA Cup in 1909. After relegations and later
promotion, the club moved from North Road and Bank Street to Old Trafford in 1910. Its traditional kit is red
</item 16>

<item 17>
Manchester United F.C.
These were dismantled in 1987 and replaced by a lighting system embedded in the roof of each stand , which remains in use today . The Taylor Report 's
requirement for an all - seater stadium lowered capacity at Old Trafford to around 44,000 by 1993 . In 1995 , the North Stand was redeveloped into three tiers ,
restoring capacity to approximately 55,000 . At the end of the 1998 -- 99 season , second tiers were added to the East and West Stands , raising capacity to
around 67,000 , and between July 2005 and May 2006 , 8,000 more seats were added via second tiers in the north - west and north - east quadrants . Part of the
new seating was used for the first time on 26 March 2006 , when an attendance of 69,070 became a new Premier League record .
</item 17>

<item 18>
Manchester United F.C.
Manchester United F.C. - Wikipedia Manchester United F.C. Jump to : navigation , search `` MUFC '' and `` Manchester United '' redirect here . For other uses ,
see MUFC ( disambiguation ) . For the basketball team , see Manchester Eagles . Not to be confused with F.C. United of Manchester . Manchester United Full name
Manchester United Football Club Nickname ( s ) The Red Devils Short name MUFC Founded 1878 ; 140 years ago ( 1878 ) , as Newton Heath LYR F.C. 1902 ; 116 years
ago ( 1902 ) , as Manchester United F.C. Ground Old Trafford Ground Capacity 74,994 Owner Manchester United plc ( NYSE : MANU ) Co-chairmen Joel and Avram
Glazer Manager José Mourinho League Premier League 2016 -- 17 Premier League , 6th of 20 Website Club website Home colours Away colours Third colours Current
season Manchester United Football Club is a professional football club based in Old Trafford , Greater Manchester , England , that competes in the Premier
League , the top flight of English football .
</item 18>

<item 19>
Manchester United F.C.
Some expansion took place in 1887 , and in 1891 , Newton Heath used its minimal financial reserves to purchase two grandstands , each able to hold 1,000
spectators . Although attendances were not recorded for many of the earliest matches at North Road , the highest documented attendance was approximately 15,000
for a First Division match against Sunderland on 4 March 1893 . A similar attendance was also recorded for a friendly match against Gorton Villa on 5 September
1889 . In June 1893 , after the club was evicted from North Road by its owners , Manchester Deans and Canons , who felt it was inappropriate for the club to
charge an entry fee to the ground , secretary A.H. Albut procured the use of the Bank Street ground in Clayton . It initially had no stands , by the start of
the 1893 -- 94 season , two had been built ; one spanning the full length of the pitch on one side and the other behind the goal at the `` Bradford end '' . At
the opposite end , the `` Clayton end '' , the ground had been `` built up , thousands thus being provided for '' .
</item 19>

<item 20>
The references document Manchester United’s attendance figures alongside those of the Premier League, Bundesliga and La Liga for 2012–13; reports on the club’s
European support, local supporters’ clubs, a claimed 333-million fanbase, Facebook popularity and crowd noise; and material on rivalries with Liverpool and
Arsenal, including Wenger–Ferguson. Sources include ESPN, The Independent, Daily Mail, BBC, The Guardian, club websites and Brand Finance (2011).
</item 20>
=== END ITEM id=3a2424d1b9de7812 ===

=== ITEM id=87cc561060f2469f ===
Gold sentences and facts:
Sentence 0: Mastodon is an American heavy metal band from Atlanta, Georgia.
  Fact 0.0: Mastodon is an American heavy metal band.
  Fact 0.1: Mastodon is from Atlanta, Georgia.
Sentence 1:  Formed in 2000, the group is composed of bassist Troy Sanders, guitarists Brent Hinds and Bill Kelliher, and drummer Brann Dailor, all of whom perform vocals in studio (except Bill Kelliher).
  Fact 1.0: Mastodon was formed in 2000.
  Fact 1.1: Mastodon is composed of bassist Troy Sanders.
  Fact 1.2: Mastodon is composed of guitarist Brent Hinds.
  Fact 1.3: Mastodon is composed of guitarist Bill Kelliher.
  Fact 1.4: Mastodon is composed of drummer Brann Dailor.
  Fact 1.5: Troy Sanders, Brent Hinds, and Brann Dailor perform vocals in the studio.
  Fact 1.6: Bill Kelliher does not perform vocals in the studio.
Sentence 2:  Mastodon has released seven studio albums, as well as a number of other records.
  Fact 2.0: Mastodon has released seven studio albums.
  Fact 2.1: Mastodon has released a number of other records.
Sentence 3:  Mastodon's second full-length release, "Leviathan", is a concept album based on the novel "Moby-Dick" by Herman Melville.
  Fact 3.0: Mastodon's second full-length release is "Leviathan".
  Fact 3.1: "Leviathan" is a concept album.
  Fact 3.2: "Leviathan" is based on the novel "Moby-Dick".
  Fact 3.3: "Moby-Dick" was written by Herman Melville.
Sentence 4: Hole was an American alternative rock band that formed in Los Angeles, California in 1989 by singer and guitarist Courtney Love and lead guitarist Eric Erlandson.
  Fact 4.0: Hole was an American alternative rock band.
  Fact 4.1: Hole formed in Los Angeles, California in 1989.
  Fact 4.2: Hole was formed by singer and guitarist Courtney Love.
  Fact 4.3: Hole was formed by lead guitarist Eric Erlandson.

Retrieved items:
<item 1>
Bullmoose
Bullmoose (aka Zach Dobbins) is a Canadian rock band formed in Elgin, Ontario in 1996.

 Three of the original members continue in the band, which today is based in Montreal.

 They include twin brothers Jeff Cowan (drums/vocals) and Seamus Cowan (bass/vocals) from Westport, Ontario and Eric Lawrance (guitar/vocals) from Delta,
Ontario, who launched the band when they attended school at Montreal.

 The band performs in the rock music genre, citing experimental influences of the late 1960s and early 1970s.
</item 1>

<item 2>
The Studdogs
The Studdogs was a rock band from Orlando, Florida.

 The band's music contains elements of punk, blues rock, garage rock, and noise rock.

 The band was formed in 2000 and stayed active until 2005.

 They released a lot of material, particularly the full-length album, "The Gospel According to the Studdogs" and the 7" vinyl 3-song EP, and gained local and
national notoriety.

 They were featured in several national music magazines, including Magnet and Amplifier.

 Comparisons were made to the Stooges, Dead Boys, and it was said they sounded "like absolute victory by way of slurring, Rolling Stones-y garage rock from
nowhere in particular."

 Their drunken, abrasive live shows often ended with someone bleeding or being thrown out of the venue.

 Their live shows were said to be "what Howling Wolf would sound like through a wall of noise and distortion."
</item 2>

<item 3>
Cosmic Dust (band)
Cosmic Dust, also known as the Cosmic Dust Fusion Band, is an instrumental jazz band formed in 1990 by Jim Templeton.

 The band was the first well-known group that guitarist Myles Kennedy played in.

 The original lineup consisted of Jim Templeton on keyboard, Gary Edighoffer on saxophone, Clipper Anderson on double bass, Myles Kennedy on guitar, and Scott
Reusser on drums.

 Kennedy eventually left the band and went on to become the lead vocalist/lead guitarist for a jazz fusion group called Citizen Swing and later an alternative
rock band called The Mayfield Four.

 Kennedy is now fronting and playing guitar for the hard rock/alternative metal band Alter Bridge, which he helped form with Creed members Mark Tremonti, Scott
Phillips, and Brian Marshall in 2004, and is also the lead vocalist for Slash's solo band on tour.
</item 3>

<item 4>
Rock Star Supernova
Rock Star Supernova was a reality television-formed supergroup consisting of drummer Tommy Lee (Mötley Crüe), bassist Jason Newsted (ex-Metallica), guitarist
Gilby Clarke (ex-Guns N' Roses) and singer Lukas Rossi.

 The band was formed during the second season of the Rock Star Reality TV series which was called .
</item 4>

<item 5>
Hole (band)
Hole was an American alternative rock band that formed in Los Angeles, California in 1989 by singer and guitarist Courtney Love and lead guitarist Eric
Erlandson.

 The band had a revolving line-up of bassists and drummers, their most prolific being drummer Patty Schemel, and bassists Kristen Pfaff (d. 1994) and Melissa
Auf der Maur.
</item 5>

<item 6>
Blackdiamondskye
Blackdiamondskye was a 2010 North American concert tour by American bands Alice in Chains, Mastodon, and Deftones.

 Blackdiamondskye is a portmanteau of the three band's most recent albums: Alice in Chains' "Black Gives Way to Blue", Deftones' "Diamond Eyes", and Mastodon's
"Crack the Skye".

 The tour kicked off on September 16 in Chicago and culminated on October 16 in Paradise, Nevada.

 The tour lasted for 19 shows over the course of one month and featured shows at both outdoor amphitheatres and indoor venues.
</item 6>

<item 7>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 7>

<item 8>
Praises to the War Machine
Praises to the War Machine is the debut and only solo release/album by heavy metal vocalist Warrel Dane from Nevermore, released on April 25, 2008.

 The album was produced by Peter Wichers, who was tapped by Dane to work on the album while Wichers was still a member of Soilwork.

 After leaving that band in 2007, Wichers co-wrote the album with Dane and played on eight of its tracks.

 Soilwork drummer Dirk Verbeuren and former Himsa guitarist Matt Wicklund also played on the album.

 Nevermore guitarist Jeff Loomis and the band's touring guitarist at the time Chris Broderick make guest appearances, along with James Murphy, who had performed
on the Nevermore album "This Godless Endeavor".

 "Praises to the War Machine" includes two cover songs, The Sisters of Mercy's "Lucretia My Reflection" and "Patterns" by Paul Simon.

 Dane had previously covered a Simon song on Nevermore's album "Dead Heart in a Dead World".
</item 8>

<item 9>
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
</item 9>

<item 10>
Meg White
Megan Martha "Meg" White (born December 10, 1974) is an American drummer and occasional singer known for her work with Jack White in the Detroit rock duo The
White Stripes.

 On an impulse, she played on Jack's drums in 1997.

 The two decided to form a band and began performing two months later, calling themselves The White Stripes because of their last name and Meg's affinity for
peppermint candy.

 The band quickly became a Detroit underground favorite, before reaching national, then international fame.

 White has been nominated for various awards as a part of the White Stripes, and has received four Grammy Awards.
</item 10>

<item 11>
The White Stripes
The White Stripes were an American rock duo formed in 1997 in Detroit, Michigan.

 The group consisted of Jack White (songwriter, vocals, guitar, piano, and mandolin) and Meg White (drums and vocals).

 After releasing several singles and three albums within the Detroit music scene, The White Stripes rose to prominence in 2002, as part of the garage rock
revival scene.

 Their successful and critically acclaimed albums "White Blood Cells" and "Elephant" drew attention from a large variety of media outlets in the United States
and the United Kingdom, with the single "Seven Nation Army" and its guitar line becoming their signature song.

 The band recorded two more albums, "Get Behind Me Satan" in 2005 and "Icky Thump" in 2007, and dissolved in 2011 after a lengthy hiatus from performing and
recording.
</item 11>

<item 12>
Mastodon (band)
Mastodon is an American heavy metal band from Atlanta, Georgia.

 Formed in 2000, the group is composed of bassist Troy Sanders, guitarists Brent Hinds and Bill Kelliher, and drummer Brann Dailor, all of whom perform vocals
in studio (except Bill Kelliher).

 They all perform vocals at live shows.

 Their musical style features progressive concepts and unique instrumentation.

 Mastodon has released seven studio albums, as well as a number of other records.

 The band's debut album, "Remission", released in 2002, garnered significant critical acclaim for its unique sound.

 Mastodon's second full-length release, "Leviathan", is a concept album based on the novel "Moby-Dick" by Herman Melville.

 Three magazines awarded the record "Album of the Year" in 2004: "Revolver", "Kerrang!

" and "Terrorizer".
</item 12>

<item 13>
Bloodstained Endurance
Bloodstained Endurance is the sixth studio album by the Norwegian black/gothic metal band Trail of Tears.

 It was the first full-length album recorded after Kjetil Nordhus, Runar Hansen, Kjell Rune Hagen and Jonathan Perez left the band in November 2006, forcing
frontman Ronny Thorsen to assemble a new band.

 It is also the first album to feature soprano Cathrine Paulsen since "A New Dimension of Might" in 2002.

 The cover, by Travis Smith, uses the band logo from that album.
</item 13>

<item 14>
Pantera
Pantera was an American heavy metal band from Arlington, Texas.

 The group was formed in 1981 by the Abbott brothers – drummer Vinnie Paul and guitarist Dimebag Darrell – along with lead vocalist Terry Glaze.

 Bassist Rex Brown joined the band the following year, replacing Tommy D. Bradford, who was the unofficial original.

 Having started as a glam metal band, Pantera released four albums during the 1980s.

 Looking for a new and heavier sound, Pantera replaced Glaze with Phil Anselmo in late 1986 and released "Power Metal" in 1988.

 With its fifth album, 1990's "Cowboys from Hell", Pantera introduced a groove metal sound.

 Pantera's sixth album, 1992's "Vulgar Display of Power", exhibited an even heavier sound. "

Far Beyond Driven" (1994) debuted at number one on the "Billboard" 200.
</item 14>

<item 15>
Nevermore
Nevermore is an American progressive metal band from Seattle, Washington, United States.

 Formed in 1991, they are known to incorporate elements from various styles such as power metal, modern hard rock, classic heavy metal and technical thrash
metal.

 The band has been on hiatus since 2011, due to personal issues between the band members.

 In April 2015, lead singer Warrel Dane confirmed that Nevermore has not disbanded, and there is a possibility for them to continue in the next two years with
another album.
</item 15>

<item 16>
The Halo Method
The Halo Method Is an American rock supergroup, formed in 2012 in Hollywood, California.

 It consisted of guitarist Ben Moody (We Are the Fallen, ex-Evanescence), drummer Miles McPherson, vocalist Lukas Rossi (ex-Rock Star Supernova, ex-Daylight
Division) and bassist Josh Newell (ex-In This Moment).
</item 16>

<item 17>
Creed (band)
Creed is an American rock band formed in 1993 in Tallahassee, Florida.

 The band's best-known line-up consists of lead vocalist Scott Stapp, guitarist and vocalist Mark Tremonti, bassist Brian Marshall, and drummer Scott Phillips.

 Creed released two studio albums, "My Own Prison" in 1997 and "Human Clay" in 1999, before Marshall left the band in 2000.

 The band's third album, "Weathered", was released in 2001 with Tremonti handling bass before the band disbanded in 2004 due to increasing tension between
members.

 Tremonti, Marshall, and Phillips went on to found Alter Bridge while Stapp followed a solo career.
</item 17>

<item 18>
Peter Wichers
Peter Wichers is best known as one of the founding members of Swedish melodic death metal band, Soilwork.

 From 1995 until late 2005, when he announced his departure from the band, he was known as the lead guitarist and also a songwriter, especially on their
"Stabbing the Drama" album., He rejoined Soilwork in 2008 and played on 2010s The Panic Broadcast and in June 2012 he quit Soilwork for the second time.

 After leaving Soilwork, he filled in for Adam Dutkiewicz when he was injured on Killswitch Engage's European tour.

 More recently, he has collaborated with singers from across the melodic death metal genre including Anders Fridén, former band mate Björn "Speed" Strid and
John Bush (vocalist of Anthrax) to make a CD much in the same style as "Roadrunner United", entitled "Nuclear Blast All-Stars".

 He also co-wrote Warrel Dane's solo record "Praises to the War Machine".
</item 18>

<item 19>
The Studdogs
The band was signed by Orange Recordings in Los Angeles and toured all over the country, sharing bills with the Demolition Doll Rods, Bob Log III, The
Fleshtones, and Immortal Lee County Killers and a one-time show with the Suicide Girls Burlesque Tour in Orlando.

 While in the Studdogs, Rich Evans began promoting concerts under the tag "Mutiny Productions".

 He now heads the independent "Florida's Dying" label, promoting and releasing material from the Florida-underground music scene.

 Kyle Justin joined the band on drums in early 2002 to replace Jason, who was moving to Texas.

 Kyle vacated his position as drummer in 2003 to pursue a music career in Los Angeles.

 Eric Gebhardt left the band in 2005 to pursue a solo career under the alias Red Mouth.
</item 19>

<item 20>
I Was Totally Destroying It
I Was Totally Destroying It is a five-piece powerpop band from Chapel Hill, North Carolina, featuring current and former members of Saddle Creek band Sorry
About Dresden.

 After self-releasing and touring the country behind their first full-length album, the band signed with Portland-based indie label Greyday Records.

 Since forming in 2007, the band has toured much of the country, playing with artists such as Conor Oberst and the Mystic Valley Band, Motion City Soundtrack,
Cursive, Superchunk, Portastatic, Ryan Ferguson (formerly of No Knife), Dear and the Headlights, Margot & the Nuclear So and So's, Snowden, Billy Bragg,
Annuals, Joan Jett, The Actual, Ozma, Polvo, Birds of Avalon and Blankface.

 Their next full-length, Horror Vacui, was released by Greyday in October 2009, and was co-produced by Josh Cain of Motion City Soundtrack.
</item 20>
=== END ITEM id=87cc561060f2469f ===

=== ITEM id=a2af4a7638259f37 ===
Gold sentences and facts:
Sentence 0: Broughtonia is a genus of orchids (family Orchidaceae) native to the Bahamas and the Greater Antilles.
  Fact 0.0: Broughtonia is a genus of orchids.
  Fact 0.1: Broughtonia belongs to the family Orchidaceae.
  Fact 0.2: Broughtonia is native to the Bahamas.
  Fact 0.3: Broughtonia is native to the Greater Antilles.
Sentence 1: Perilla is a genus consisting of one major Asiatic crop species "P. frutescens" and a few recognized wild species in nature, belonging to the mint family, Lamiaceae.
  Fact 1.0: Perilla is a genus.
  Fact 1.1: Perilla consists of one major Asiatic crop species, P. frutescens.
  Fact 1.2: Perilla includes a few recognized wild species in nature.
  Fact 1.3: Perilla belongs to the mint family, Lamiaceae.

Retrieved items:
<item 1>
Monardella lanceolata
Monardella lanceolata is a species of flowering plant in the mint family known by the common names mustang mint and mustang monardella.

 It is native to the mountains of California and Baja California, where it grows in chaparral, woodland, rocky slopes, and often disturbed habitat types.
</item 1>

<item 2>
Myrsine
Myrsine is a genus of flowering plants in the family Primulaceae.

 It was formerly placed in the family Myrsinaceae before this was merged into the Primulaceae.

 It is found nearly worldwide, primarily in tropical and subtropical areas.

 It contains about 200 species, including several notable radiations, such as the matipo of New Zealand and the kōlea of Hawaiʻ i (the New Zealand "black
matipo", "Pittosporum tenuifolium", is not related to "Myrsine").

 In the United States, members of this genus are known as colicwood.

 Some species, especially "M. africana", are grown as ornamental shrubs.
</item 2>

<item 3>
Bognera
Bognera is a monotypic genus of flowering plants in the Araceae family.

 The single species that makes up the genus is Bognera recondita.

 The word "recondita" means "hidden" referring to the fact that the plant is only found in remote areas of Amazonian Brazil near the Peruvian border.

 The species was discovered in the late 1970s and was originally placed in the genus "Ulearum".

 In 1984 a new genus, "Bognera" named after the German Aroid specialist Josef Bogner, was created for it.

 "Bognera" is believed to be closely related to "Dieffenbachia".
</item 3>

<item 4>
Broussaisia
Broussaisia arguta, the kanawao, is a species of perennial flowering plant in the "Hydrangea" family, Hydrangeaceae, that is endemic to Hawaiʻ i.

 It is the only species in the monotypic genus Broussaisia.
</item 4>

<item 5>
Agastache urticifolia
Agastache urticifolia is a species of flowering plant in the mint family known by the common name nettleleaf giant hyssop or horse mint.

 It is native to western North America from British Columbia to California to Colorado, where it grows in many habitat types.

 This is an aromatic perennial herb growing an erect stem with widely spaced leaves, each lance-shaped to nearly triangular and toothed.

 The leaves are up to 8 centimeters long and 7 wide.

 The inflorescence is a dense spike of many flowers.

 Each flower has long sepals tipped with bright purple and tubular corollas in shades of pink and purple.

 The fruit is a light brown, fuzzy nutlet about 2 millimeters long.

 The plant was used medicinally by several Native American groups, especially the leaves.
</item 5>

<item 6>
Perilla
Perilla is a genus consisting of one major Asiatic crop species "P. frutescens" and a few recognized wild species in nature, belonging to the mint family,
Lamiaceae.

 It encompasses several distinct varieties of Asian herb, seed, and vegetable crop, including "P. frutescens" (deulkkae) and "P. frutescens" var.

 "crispa" (shiso).

 The genus name "Perilla" is also a frequently employed common name ("perilla"), applicable to all varieties.

 Perilla varieties are cross-fertile and intra-specific hybridization occurs naturally.

 Some varieties are considered invasive.
</item 6>

<item 7>
Stachys pycnantha
Stachys pycnantha is a species of flowering plant in the mint family known by the common name shortspike hedgenettle.

 It is native to California, where it is known from many types of mountain and foothill habitat.

 This mint produces several stems usually exceeding 60 centimeters in height.

 It is hairy and glandular and very aromatic.

 The leaves have lance-shaped or oval blades borne on short petioles.

 The inflorescence is usually a single cluster or interrupted series of a few clusters of flowers, with up to 12 flowers per cluster.

 The tubular corolla is up to a centimeter long and white to pink in color.

 It is borne in a hairy calyx of sepals.
</item 7>

<item 8>
Bothriochloa ischaemum
Bothriochloa ischaemum is a species of perennial grass in the family Poaceae, found throughout much of the world.

 It is commonly known as yellow bluestem.

 Two varieties are recognized, of which "Bothriochloa ischaemum" var.

 "ischaemum" is native to Europe, Asia, and Africa and naturalized elsewhere, and var.

 "songarica" is native to Asia and naturalized elsewhere.

 Var.

 "songarica" is an invasive weed in Texas, where it is known as "King Ranch bluestem"; it has displaced native grasses in large areas of central and south
Texas.
</item 8>

<item 9>
Miltoniopsis
Miltoniopsis, abbreviated Mltnps in horticultural trade, is a genus of orchids native to Costa Rica, Panama, Venezuela, Colombia, Ecuador, and Peru.

 This genus comprises 5 species.

 Miltoniopsis's common name is Pansy Orchid.
</item 9>

<item 10>
Thonningia
Thonningia is a monotypic genus of flowering plants in the family Balanophoraceae containing the single species Thonningia sanguinea.

 It is distributed throughout much of southern and western Africa, particularly the tropical regions.

 Common names for the plant include ground pineapple.

 A familiar plant to humans, it has an extremely long list of common names in many African languages.

 Many names are inspired by the resemblance of the plant's inflorescence to a pineapple or palm tree.

 Some of the names can be translated as pineapple of the bush (from Anyi), duiker's kolanut (from Igala), and crown of the ground (from Yoruba).
</item 10>

<item 11>
Duranta
Duranta is a genus of flowering plants in the verbena family, Verbenaceae.

 It contains 17 species of shrubs and small trees that are native from southern Florida to Mexico and South America.

 They are commonly cultivated as hedges and ornamental plants.
</item 11>

<item 12>
Butea
Butea is a genus of flowering plants belonging to the pea family, Fabaceae.

 It is sometimes considered to have only two species, "B. monosperma" and "B. superba", or is expanded to include four or five species.
</item 12>

<item 13>
Shiso
Perilla frutescens var.

 "crispa", also called shiso ( , from Japanese シソ ) is a variety of species "Perilla frutescens" of the genus "Perilla", belonging to the mint family,
Lamiaceae.

 The plant occurs in red (purple-leaved) or green-leaved forms.

 Shiso is a perennial plant that may be cultivated as an annual in temperate climates, and occurs in both red- (or purple-) leaved and green forms.

 There are also frilly, ruffled-leaved forms called "chirimen-jiso" and forms that are red only on top, called "katamen-jiso".
</item 13>

<item 14>
Perilla frutescens
Perilla frutescens, commonly called perilla or Korean perilla, is a species of "Perilla" in the mint family Lamiaceae.

 It is an annual plant native to Southeast Asia and Indian highlands, and grown in the Korean peninsula, Southern China and India.

 Known as "deulkkae" (들깨 ) in Korean, the plant was introduced into Korea before the Unified Silla era, when it started to be widely cultivated.
</item 14>

<item 15>
Lamiaceae
or Labiatae is a family of flowering plants commonly known as the mint or deadnettle family.

 Many of the plants are aromatic in all parts and include widely used culinary herbs, such as basil, mint, rosemary, sage, savory, marjoram, oregano, hyssop,
thyme, lavender, and perilla.

 Some species are shrubs, trees (such as teak), or, rarely, vines.

 Many members of the family are widely cultivated, not only for their aromatic qualities but also their ease of cultivation, since they are readily propagated
by stem cuttings.

 Besides those grown for their edible leaves, some are grown for decorative foliage, such as "Coleus".

 Others are grown for seed, such as "Salvia hispanica" (chia), or for their edible tubers, such as "Plectranthus edulis", "Plectranthus esculentus",
"Plectranthus rotundifolius", and "Stachys affinis" (Chinese artichoke).
</item 15>

<item 16>
Perilla ketone
Perilla ketone is a natural terpenoid that consists of a furan ring with a six-carbon side chain containing a ketone functional group.

 It is a colorless oil that is sensitive to oxygen, becoming colored upon standing.

 The ketone was identified in 1943 by Sebe as the main component of the essential oil of Perilla frutescens.

 Perilla ketone is present in the leaves and seeds of purple mint ("Perilla frutescens"), which is toxic to some animals.

 When cattle and horses consume purple mint when grazing in fields in which it grows, the perilla ketone causes pulmonary edema leading to a condition sometimes
called perilla mint toxicosis.
</item 16>

<item 17>
Samuel Bonsall Parish
"brachyloba", "Orobanche parishii" ssp.

 "parishii", "Perideridia parishii", "Phacelia parishii", "Plagiobothrys parishii", "Puccinellia parishii", "Silene parishii", "Solanum parishii", "Stipa
parishii", "Symphoricarpos parishii", "Tauschia parishii", "Trichostema parishii", "Viguiera parishii", and others.
</item 17>

<item 18>
Broughtonia
Broughtonia is a genus of orchids (family Orchidaceae) native to the Bahamas and the Greater Antilles.

 The genus is abbreviated Bro in trade journals.
</item 18>

<item 19>
Lamiaceae (mint family) includes aromatic culinary, medicinal, ornamental, seed, and tuber crops. Perilla comprises cross-fertile Asian herbs, notably Korean
perilla and red or green shiso; its perilla ketone can cause fatal pulmonary edema in grazing cattle and horses. Ocimum includes basil and holy basil. Other
described mints include California’s shortspike hedgenettle and mustang mint, and western North America’s medicinal nettleleaf giant hyss
</item 19>

<item 20>
Ocimum
Ocimum is a genus of aromatic annual and perennial herbs and shrubs in the family Lamiaceae, native to the tropical and warm temperate regions of all 6
inhabited continents, with the greatest number of species in Africa.

 Its best known species are the cooking herb Cooking basil, "O. basilicum" and the medicinal herb Tulsi (holy basil), "O. tenuiflorum".
</item 20>
=== END ITEM id=a2af4a7638259f37 ===

=== ITEM id=62b236fe54e0c964 ===
Gold sentences and facts:
Sentence 0: `` A Whiter Shade of Pale '' is the debut single by the British rock band Procol Harum , released 12 May 1967 . The single reached number one in the UK Singles Chart on 8 June 1967 and stayed there for six weeks . Without much promotion , it reached number 5 on the Bilboard pop chart in the United States . One of the anthems of the 1967 Summer of Love , it is one of fewer than 30 singles to have sold over 10 million copies worldwide .
  Fact 0.0: "A Whiter Shade of Pale" is the debut single by the British rock band Procol Harum.
  Fact 0.1: "A Whiter Shade of Pale" was released on 12 May 1967.
  Fact 0.2: "A Whiter Shade of Pale" reached number one in the UK Singles Chart on 8 June 1967.
  Fact 0.3: "A Whiter Shade of Pale" stayed at number one in the UK Singles Chart for six weeks.
  Fact 0.4: Without much promotion, "A Whiter Shade of Pale" reached number 5 on the Billboard pop chart in the United States.
  Fact 0.5: "A Whiter Shade of Pale" is one of the anthems of the 1967 Summer of Love.
  Fact 0.6: "A Whiter Shade of Pale" is one of fewer than 30 singles to have sold over 10 million copies worldwide.

Retrieved items:
<item 1>
A Whiter Shade of Pale
They also pointed out that there were no time limits to copyright claims under English law . The right to future royalties was therefore returned to Fisher .
Both the musicological basis of the judgment and its effect on the rights of musicians who contribute composition to future works have drawn some attention in
the music world . Chart performance ( edit ) Weekly singles charts ( edit ) Chart ( 1967 ) Peak position Australia Go - Set Austria Belgium Canada RPM Top
Singles Canada RPM Adult Contemporary France Germany Ireland Italy New Zealand ( Listener ) Norway Poland Spain United Kingdom United States 5 Chart ( 1972 )
Peak position Netherlands ( Single Top 100 ) Year - end charts ( edit ) Chart ( 1967 ) Ranking Australia 14 Canada 27 United States 38 Chart ( 1972 ) Ranking
Netherlands ( Single Top 100 ) 18 Annie Lennox version ( edit ) `` A Whiter Shade of Pale '' Single by Annie Lennox from the album Medusa B - side `` Heaven ''
`` ( I 'm Always Touched By Your ) Presence , Dear '' Released May 1995 Format CD single Length 5 : 15 Label Arista Songwriter ( s ) Gary Brooker , Matthew
Fisher ,
</item 1>

<item 2>
A Whiter Shade of Pale
ISBN 978 - 1 - 4549 - 2052 - 6 . External links ( edit ) Lyrics of this song at MetroLyrics A Whiter Shade of Pale : authorised lyrics of all four verses ``
Procol Harum : The ultimate tale of A Whiter Shade Of Pale '' , article on the song 's 40th anniversary , from Classic Rock magazine Bill Eyden Obituary Procol
Harum -- A Whiter Shade Of Pale ,
</item 2>

<item 3>
A Whiter Shade of Pale
Black - and - white footage of the performance has been shown online . The song represents 1967 on the 2004 DVD release Top of the Pops 40th Anniversary 1964 --
2004 . There was also a film shot as part of Joel Gallen 's Deja - View music video series . Originally airing on various networks in late 1985 through 1986 ,
this video starred Harry Dean Stanton and Bernie Taupin , but featured no member of the band . It has also aired on VH1 Classic , and has recently surfaced
online . Authorship lawsuit ( edit ) In 2005 , former Procol Harum organist Matthew Fisher filed suit in the High Court against Gary Brooker and his publisher ,
claiming that he co-wrote the music for the song . Fisher won the case on 20 December 2006 but was awarded 40 % of the composers ' share of the music copyright
, rather than the 50 % he was seeking and was not granted royalties for the period before 2005 .
</item 3>

<item 4>
A Whiter Shade of Pale
In 1998 the song was inducted into the Grammy Hall of Fame . More than 1000 recorded cover versions by other artists are known . The song has been included in
many music compilations over the decades and has also been used in the soundtracks of numerous films , including The Big Chill , Purple Haze , Breaking the
Waves , The Boat That Rocked , Martin Scorsese 's segment of New York Stories , Stonewall , Oblivion and Ken Burns and Lynn Novick 's documentary series The
Vietnam War . Cover versions of the song have also been featured in many films , for example , by King Curtis in Withnail and I and by Annie Lennox in The Net .
The original writing credits were for Brooker and Reid only . On 30 July 2009 , Matthew Fisher won co-writing credit for the music in a unanimous ruling from
the Law Lords .
</item 4>

<item 5>
A Whiter Shade of Pale
Other observers have also commented that the lyrics concern a sexual relationship . Contrary to the above interpretations , Reid was quoted in the February 2008
issue of Uncut magazine as saying : I was trying to conjure a mood as much as tell a straightforward , girl - leaves - boy story . With the ceiling flying away
and room humming harder , I wanted to paint an image of a scene . I was n't trying to be mysterious with those images , I was trying to be evocative . I suppose
it seems like a decadent scene I 'm describing . But I was too young to have experienced any decadence , then . I might have been smoking when I conceived it ,
but not when I wrote . It was influenced by books , not drugs . Structurally and thematically , the song is unusual in many respects . While the recorded
version is 4 : 03 long , it is composed of only two verses , each with chorus . The piece is also more instrument - driven than most songs of the period , and
with a much looser rhyme scheme .
</item 5>

<item 6>
A Whiter Shade of Pale
A Whiter Shade of Pale - wikipedia A Whiter Shade of Pale Jump to : navigation , search `` A Whiter Shade of Pale '' A-side label of the UK vinyl single Single
by Procol Harum from the album Procol Harum B - side `` Lime Street Blues '' Released 12 May 1967 Format 7 - inch record Recorded Olympic Sound Studios , London
Genre Baroque pop Length 4 : 03 Label Deram Songwriter ( s ) Gary Brooker , Keith Reid , Matthew Fisher Producer ( s ) Denny Cordell Procol Harum singles
chronology `` A Whiter Shade of Pale '' ( 1967 ) `` Homburg '' ( 1967 ) `` A Whiter Shade of Pale '' ( 1967 ) `` Homburg '' ( 1967 ) `` A Whiter Shade of Pale
'' is the debut single by the British rock band Procol Harum , released 12 May 1967 . The single reached number one in the UK Singles Chart on 8 June 1967 and
stayed there for six weeks . Without much promotion , it reached number 5 on the Bilboard pop chart in the United States .
</item 6>

<item 7>
A Whiter Shade of Pale
In two weeks it reached number 1 , where it stayed for six weeks . Writing in 2005 , Jim Irvin of Mojo said that its arrival at number 1 on 8 June 1967 , on the
same day that the Beatles ' Sgt . Pepper 's Lonely Hearts Club Band topped the national albums chart , marked the start of the Summer of Love in Britain .
According to music journalist and author Harvey Kubernik , in the context of the Summer of Love , `` A Whiter Shade of Pale '' was the `` one song ( that )
stood above all others , its Everest - like status conferred by no less than John Lennon and Paul McCartney , who were enthralled by the Chaucerian wordplay and
heavenly Baroque accompaniment '' . Kubernik also writes that , amid the search for higher consciousness during the flower power era , the song `` galvanised a
congregation of disaffected youth dismissive of traditional religion but anxious to achieve spiritual salvation '' .
</item 7>

<item 8>
A Whiter Shade of Pale
Lyrics ( edit ) Reid got the title and starting point for the song at a party . He overheard someone at the party saying to a woman , `` You 've turned a whiter
shade of pale '' , and the phrase stuck in his mind . The original lyrics had four verses , of which only two are heard on the original recording . The third
verse has been heard in live performances by Procol Harum , and more seldom also the fourth . The author of Procol Harum : Beyond the Pale , Claes Johansen ,
suggests that the song `` deals in metaphorical form with a male / female relationship which after some negotiation ends in a sexual act '' . This is supported
by Tim de Lisle in Lives of the Great Songs , who remarks that the lyrics concern a drunken seduction , which is described through references to sex as a form
of travel , usually nautical , using mythical and literary journeys . Other observers have also commented that the lyrics concern a sexual relationship .
</item 8>

<item 9>
A Whiter Shade of Pale
live video from Eagle Rock Entertainment 's official channel on YouTube `` A Whiter Shade of Pale '' Scopitone film on YouTube Preceded by `` Silence is Golden
'' by The Tremeloes UK Singles Chart number one single 8 June 1967 -- 18 July 1967 ( six weeks ) Succeeded by `` All You Need Is Love '' by The Beatles Preceded
by `` Black Velvet Band '' by Johnny McEvoy Ireland 1967 number one single 22 June 1967 -- 19 July 1967 ( five weeks ) Succeeded by `` Black Velvet Band '' by
Johnny McEvoy Preceded by `` This is My Song '' by Petula Clark Australia 1967 number one single 8 July 1967 -- 28 July 1967 ( three weeks ) Succeeded by `` All
You Need is Love / Baby ,
</item 9>

<item 10>
A Whiter Shade of Pale
Compilation albums Super Hits The Greatest Hits The Ultimate Box Tops The Best of the Box Tops - Soul Deep Songs `` The Letter '' `` A Whiter Shade of Pale ''
`` Neon Rainbow '' `` Cry Like a Baby '' `` You Keep Me Hangin ' On '' Related articles Big Star Bell Records Sundazed Records Retrieved from ``
https://en.wikipedia.org/w/index.php?title=A_Whiter_Shade_of_Pale&oldid=838173310 '' Categories : Procol Harum songs 1967 singles Brit Award for British Single
Debut singles UK Singles Chart number - one singles Number - one singles in Germany Number - one singles in Australia Number - one singles in New Zealand Irish
Singles Chart number - one singles Deram Records singles Arista Records singles Songs with lyrics by Keith Reid Song recordings produced by Denny Cordell Shorty
Long songs Annie Lennox songs R.B. Greaves songs The Box Tops songs Songs written by Gary Brooker Proto - prog songs Hidden categories : CS1 maint : BOT :
original - url status unknown CS1 Dutch - language sources ( nl ) Articles with hAudio microformats All articles with unsourced statements Articles with
unsourced statements from July 2017 Singlechart usages for Flanders Singlechart
</item 10>

<item 11>
A Whiter Shade of Pale
Contents ( hide ) 1 Recording and personnel 2 Lyrics 3 Composition 4 Release and reception 5 Promotional films 6 Authorship lawsuit 7 Chart performance 7.1
Weekly singles charts 7.2 Year - end charts 8 Annie Lennox version 8.1 Charts 9 References 10 Sources 11 External links Recording and personnel ( edit ) The
song was performed and recorded at Olympic Sound Studios in London , England , with Gary Brooker providing the vocals and piano , Matthew Fisher on a Hammond M
- 102 organ , David Knights on bass and Ray Royer on guitar . Drums were by session drummer Bill Eyden . A few days later , the song was re-recorded with the
band 's then newly recruited drummer Bobby Harrison , but that version was discarded , and one of the original mono recordings was chosen for release . Producer
for the record was Denny Cordell , and Keith Grant was the sound engineer . The song was included on the US release of the Procol Harum album , in September
1967 , but not on the later UK version . Lyrics ( edit ) Reid got the title and starting point for the song at a party .
</item 11>

<item 12>
A Whiter Shade of Pale
`` A Whiter Shade of Pale '' has continued to receive critical acclaim . Along with Queen 's `` Bohemian Rhapsody '' , `` A Whiter Shade of Pale '' was jointly
recognised as `` The Best British Pop Single 1952 -- 1977 '' at the BRIT Awards , part of Elizabeth II 's Silver Jubilee . In 1998 the song was inducted into
the Grammy Hall of Fame . In 2004 , it appeared at number 57 on Rolling Stone magazine 's list of the `` 500 Greatest Songs of All Time '' . British TV station
Channel 4 placed the song at number 19 in its chart of `` The 100 Greatest No. 1 Singles '' . In 2018 , the song was inducted into the Rock and Roll Hall of
Fame in a new category for singles . Promotional films ( edit ) One of the clips for the song was filmed at Witley Court , part of which was gutted by fire in
1937 . The first promotional clip for `` A Whiter Shade of Pale '' was shot in the ruins of Witley Court in Worcestershire , England .
</item 12>

<item 13>
A Whiter Shade of Pale
You 're a Rich Man '' by The Beatles Procol Harum Gary Brooker Geoff Dunn Matt Pegg Josh Phillips Geoff Whitehorn Dave Ball Graham Broad Dave Bronze Pete Brown
Mark Brzezicki Alan Cartwright Chris Copping Matthew Fisher Mick Grabham Bobby Harrison David Knights Dee Murray Keith Reid Tim Renwick Ray Royer Don Snow Peter
Solley Henry Spinetti Jerry Stevenson Robin Trower Ian Wallace B.J.
</item 13>

<item 14>
A Whiter Shade of Pale
In his 1981 article on the musical and societal developments of 1967 , for The History of Rock , sociomusicologist Simon Frith described `` A Whiter Shade of
Pale '' as the year 's `` most distinctive single '' , through its combination of `` white soul vocal and a Bach organ exercise '' and enigmatic lyrics that ``
hinted at a vital secret open only to people in the right , drug - determined , state of mind '' . In the United States , the single reached number 5 on the
Billboard Hot 100 and sold over 1 million copies . It also peaked at number 22 on the soul charts there . In the Netherlands , the song entered the chart at
number 1 in June 1967 and again reached number 1 in July 1972 . A May 1972 re-release on Fly Records stayed in the UK charts for a total of 12 weeks and peaked
at number 13 . `` A Whiter Shade of Pale '' has continued to receive critical acclaim .
</item 14>

<item 15>
A Whiter Shade of Pale
Matthew Fisher , Keith Reid Producer ( s ) Stephen Lipson Annie Lennox singles chronology `` No More `` I Love You 's '' '' ( 1995 ) `` A Whiter Shade of Pale
'' ( 1995 ) `` Waiting in Vain '' ( 1995 ) `` No More `` I Love You 's '' '' ( 1995 ) `` A Whiter Shade of Pale '' ( 1995 ) `` Waiting in Vain '' ( 1995 ) `` A
Whiter Shade of Pale '' was covered by Annie Lennox for her 1995 album Medusa . It was released as the second single in May 1995 and became a top - forty hit in
Europe and Canada .
</item 15>

<item 16>
A Whiter Shade of Pale
Its unusually allusive and referential lyrics are much more complex than most lyrics of the time ( for example , the chorus focuses on Chaucer 's `` The Miller
's Tale '' ) . Thus , this piece can be considered an early example of progressive rock . The phrase a whiter shade of pale has since gained widespread use in
the English language , noticed by several dictionaries . As such , the phrase is today often used in contexts independent of any consideration of the song . It
has also been heavily paraphrased , in forms like `` an Xer shade of Y '' , to the extent that it has been recognised as a snowclone -- a type of cliché and
phrasal template . Composition ( edit ) The song 's distinctive , Bach - inspired organ part was played on a Hammond M102 . The song is in moderate time in C
major and is characterised by the bassline moving stepwise downwards in a repeated pattern throughout . In classical music this is known as a ground bass . The
harmonic structure is identical for the organ melody , the verse and the chorus , except that the chorus finishes with a cadence .
</item 16>

<item 17>
A Whiter Shade of Pale
It features four of the five musicians who played on the hit single : Gary Brooker , Matthew Fisher , David Knights and Ray Royer , in performance and walking
through the ruins . Only the drummer in the video is n't on the record : early band member Bobby Harrison is seen miming to session man Bill Eyden 's drumming .
The film was directed by Peter Clifton , whose insertion of Vietnam War newsreel footage caused it to be banned from airplay on the BBC 's Top of the Pops TV
show . Procol Harum subsequently made a second promotional clip , using `` Scopitone '' technology . By this time , Robin Trower and B.J. Wilson had replaced
Royer and Harrison in the band , so only three of the five musicians on the recording are represented . No performance footage appears in this film -- only
scenes of the five musicians cavorting around London and running across fields . The same lineup , with Fisher wearing a monk 's cowl , mimed to the song on Top
of the Pops , although Brooker sang live . Black - and - white footage of the performance has been shown online .
</item 17>

<item 18>
A Whiter Shade of Pale
ISBN 978 - 0 - 19 - 280650 - 5 . Jump up ^ `` ' A Whiter shade of pale ' in common parlance '' . Retrieved 23 June 2009 . Jump up ^ `` The Snowclones Database
'' . Archived from the original on 22 June 2009 . Retrieved 29 June 2009 . Jump up ^ Pullum , Geoffrey K ; Liberman , Mark ( 2006 ) . Far from the Madding
Gerund and Other Dispatches from the Language Log . Wilsonville , Or. : William , James & Co . ISBN 978 - 1 - 59028 - 055 - 3 . Jump up ^ Moore , A. , speaking
on BBC Radio 4 programme , Soul Music , 11 April 2018 . http://www.bbc.co.uk/programmes/p063z3s5 Jump up ^ Stoppard , T. ( 1982 , p. 74 ) The Real Thing .
London , Faber and Faber .
</item 18>

<item 19>
A Whiter Shade of Pale
One of the anthems of the 1967 Summer of Love , it is one of fewer than 30 singles to have sold over 10 million copies worldwide . With its Bach - derived
instrumental melody , soulful vocals , and unusual lyrics -- by the song 's co-authors Gary Brooker , Keith Reid and Matthew Fisher -- `` A Whiter Shade of Pale
'' reached No. 1 in several countries when released in 1967 . In the years since , it has become an enduring classic . It was the most played song in the last
75 years in public places in the UK ( as of 2009 ) , and the United Kingdom performing rights group Phonographic Performance Limited in 2004 recognised it as
the most - played record by British broadcasting of the past 70 years . Also in 2004 , Rolling Stone placed `` A Whiter Shade of Pale '' 57th on its list of the
500 Greatest Songs of All Time . In 1977 , the song was named joint winner ( along with Queen 's `` Bohemian Rhapsody '' ) of `` The Best British Pop Single
1952 -- 1977 '' at the Brit Awards .
</item 19>

<item 20>
A Whiter Shade of Pale
Jump up ^ Beckerman , Jim ( 21 March 2015 ) . `` ' Walk Away Renee ' collaborator Michael Brown of Englewood Cliffs , dies at 65 '' . The Record . Archived from
the original on 9 August 2016 . CS1 maint : BOT : original - url status unknown ( link ) Jump up ^ `` EveryHit.com '' . everyHit.com . Retrieved 21 February
2012 . Jump up ^ Whitburn , Joel ( 2006 ) . The Billboard Book of Top 40 Hits . Billboard Books . Jump up ^ `` Procul Harum Signer Gary Brooker Wins A Whiter
Shade of Pale Royalty Court Battle '' . The Mirror . Retrieved 30 October 2012 . Jump up ^ `` Show 49 - The British are Coming ! The British are Coming ! : With
an emphasis on Donovan , the Bee Gees and the Who . ( Part 6 ) : UNT Digital Library '' . Digital.library.unt.edu. 5 August 2011 . Retrieved 21 February 2012 .
</item 20>
=== END ITEM id=62b236fe54e0c964 ===
