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

=== ITEM id=bf61ef3449ab8789 ===
Gold sentences and facts:
Sentence 0: Ranger Rick, originally Ranger Rick's Nature Magazine, is a children’s nature magazine that is published by the United States National Wildlife Federation.
  Fact 0.0: Ranger Rick was originally called Ranger Rick's Nature Magazine
  Fact 0.1: Ranger Rick is a children's nature magazine
  Fact 0.2: Ranger Rick is published by the United States National Wildlife Federation
Sentence 1: TENNIS is an American sports magazine owned by the Sinclair Broadcast Group.
  Fact 1.0: TENNIS is an American sports magazine
  Fact 1.1: TENNIS is owned by the Sinclair Broadcast Group

Retrieved items:
<item 1>
Rap-Up
Rap-Up is a magazine launched in 2001 by founder Devin Lazerine.

 The publication was originally a website devoted to hip hop, until Lazerine decided to pitch the possibility of a magazine to several publishers.

 The magazine is focused on the hip hop and R&B aspect of the music industry, and predominantly features interviews with artists, actors and other entertainers.

 Issued quarterly, the magazine's target audience was the 14 to 28 demographic, although the demographic has become older over time.
</item 1>

<item 2>
Golf Digest
Golf Digest is a monthly golf magazine published by Condé Nast Publications in the United States.

 It is a generalist golf publication covering recreational golf and men's and women's competitive golf.

 Condé Nast Publications also publishes the more specialized "Golf for Women", "Golf World" and "Golf World Business".

 The magazine started in 1950, and was sold to The New York Times Company in 1969.

 The Times company sold their magazine division to Condé Nast in 2001.

 The headquarters of "Golf Digest" is in Des Moines, Iowa.
</item 2>

<item 3>
El Gráfico
El Gráfico is a classic monthly Argentine sports magazine.

 The magazine was originally published as a weekly newspaper in May 1919, and then turned to a sports magazine exclusively.

 It has been scheduled monthly from 2002.

 "El Gráfico" is one of the most regarded sports magazines not only in Argentina but in Latin America.

 The magazine was nicknamed "La Biblia del deporte" ("The Bible of sports") due to its chronicles, notable journalists and collaborators and its photography.
</item 3>

<item 4>
The material compiles tennis results and player biographies. Sherwood Stewart and Ferdi Taygan won the 1982 French Open doubles and finished runner-up at the
Volvo Masters and U.S. Pro Indoor; Stewart later partnered others. Jorge Lozano, a Mexican doubles No. 4, won nine doubles titles, including two French Open
mixed doubles crowns, and captained Mexico’s Davis Cup team. Brazilian Carlos Fernandes reached the 1961 French Open quarterfinals. Argentine Javier Fr
</item 4>

<item 5>
Dick Gordon (sports writer)
Charles Richards Gordon, known as Dick "Scoop" Gordon (January 15, 1911 – December 8, 2008), was an American sports journalist whose works were a regular
feature in venerable sports magazines like "The Sporting News", "Sports Illustrated", and "Baseball Digest".

 After earning his nickname "Scoop" in 1930 by reporting for "The Daily Princetonian" that golfing legend Bobby Jones would be retiring from active competition,
Gordon went on to a sports reporting career which ended in 2008.
</item 5>

<item 6>
Computer Magazine
"Computer Magazine" is a free publication (in addition to their webcasts and other resources) sponsored by the nonprofit UTCP (United Technology and Computing
Professionals) organization, and as such charges no fees for the publication nor is influenced by advertising, so their reviews are relied on in the industry
and considered unbiased and thorough.

 "Computer Magazine" is one of the early large technology publications and resources available on the web still existent and thriving today and that has
remained independent.

 ComputerMagazine.com is a tech news and resources consolidator that publishes part of the site in a semi-time line/blogging format that is popular among their
wide following of subscriber and non-subscriber readers, allowing readers to respond and comment on various articles.

 Site contributors include many of the well known technology authors, experts and publication sources, content and articles are provided by major technology
syndicators and by external expert technology sources (such as "Computer World", "Information Week", "Network World", "Wired," "Time", etc.)
</item 6>

<item 7>
Adventist Review
The Adventist Review is the official newsmagazine of the Seventh-day Adventist Church.

 Commonly known as the Review, it is published weekly by the Review and Herald Publishing Association.

 The Review and Herald also publishes a sister magazine, "Adventist World".

 The magazine is headquartered in Silver Spring, Maryland.

 The current editor of the "Adventist Review" is Bill Knott.

 The magazine currently has nearly 30,000 paying subscribers.

 Its library reference number is OCLC 9572173  .
</item 7>

<item 8>
Memphis Sport
Memphis Sport is a sports and fitness magazine featuring articles on local and regional teams, players and events.

 In addition, "Memphis Sport" focuses on health and fitness for an active lifestyle.

 The magazine debuted in Memphis, Tennessee in July 2006.

 Local franchises covered include the University of Memphis Tigers, Memphis Redbirds, Mississippi Riverkings and Tennessee Titans.
</item 8>

<item 9>
Tennis (magazine)
TENNIS is an American sports magazine owned by the Sinclair Broadcast Group.

 There are eight issues per year covering the world of tennis.

 The "tennis.com" website is an offshoot of the magazine and part of the same media company.
</item 9>

<item 10>
Football World
Football World, later renamed "Athletic World", was an American magazine devoted to the coverage of inter-collegiate sports.

 Its masthead described it as "A Magazine With a Mission to Serve the College Man," a publication "devoted to Inter-collegiate Athletics and sports of Amateur
standing only."

 It was founded in 1921 by J. D. Fetzer.

 The name of the magazine was later changed to "Athletic World" as the coverage extended to a broader range of sports, including women's swimming.

 Unlike other sports magazines of the era, which focused on promoting a healthy lifestyle, "Football World/Athletic World" celebrated the entertainment value of
sports with a special emphasis on the personalities of famous athletes.

 The magazine was renamed "Outing" in December 1924, reflecting a change in its focus.
</item 10>

<item 11>
André Laguerre
Marc André Laguerre (February 21, 1915 – January 18, 1979) was a journalist and magazine editor, best known as the managing editor of "Sports Illustrated" from
1960 to 1974, during which time he oversaw the growth in the magazine from a niche publication to become the industry leader in weekly sports magazines.

 It was under his leadership that the annual "Sports Illustrated Swimsuit Issue" was first published.

 When he retired in 1974, he had been managing editor of the magazine for 704 issues, then a record among magazines published by Time, Inc., SI's parent
company.
</item 11>

<item 12>
Guitar World
Guitar World is a monthly music magazine devoted to guitarists, published since July 1980.

 It contains original interviews, album and gear reviews, and guitar and bass tablature of approximately five songs each month.

 The magazine is published 13 times per year (12 monthly issues and a holiday issue).

 Formerly owned by Harris Publications, Future US bought the magazine in 2003.

 In 2012, NewBay Media bought the Music division of Future US.

 The latter company also published a spin-off title, Guitar Legends, each issue of which typically combined past articles from "Guitar World" under a specific
theme.
</item 12>

<item 13>
Football Weekly is The Guardian’s football podcast: Mondays, with Thursday spin-off Football Weekly Extra; it aired daily during major tournaments from Euro
2008 to Euro 2016. Football World, founded in 1921, became Athletic World and then Outing in 1924. World Soccer, established in 1960, covers international
football and belongs to the European Sports Magazines group. TENNIS publishes eight issues yearly. Argentina’s El Gráfico, founded in 1919, is
</item 13>

<item 14>
Ranger Rick
Ranger Rick, originally Ranger Rick's Nature Magazine, is a children’s nature magazine that is published by the United States National Wildlife Federation.

 The magazine offers feature articles and activities for children, ages 7 and up, in order to spark their interest in the outdoors and become more actively
involved in the environment.

 The magazine's primary intention is to instill a passion for nature and promote activity outdoors.

 NWF also publishes two companion magazines, "Ranger Rick Jr.", which is aimed at ages 4–7, and "Ranger Rick Cub", which is aimed at kids 0–4 years old.)
</item 14>

<item 15>
Bicycling (magazine)
Bicycling is a cycling brand published by Rodale, Inc. in Emmaus, Pennsylvania.

 "Bicycling" claims to be the world’s largest cycling magazine.
</item 15>

<item 16>
National Review
National Review (NR) is an American semi-monthly conservative editorial magazine focusing on news and commentary pieces on political, social, and cultural
affairs.

 The magazine was founded by the author William F. Buckley Jr. in 1955.

 It is currently edited by Rich Lowry.
</item 16>

<item 17>
The entries cover magazines, journalists, writers, and the meaning of “review.” Children’s titles include bimonthly Jack and Jill and National Wildlife
Federation nature magazines Ranger Rick, Ranger Rick Jr., and Ranger Rick Cub. Women’s magazines include Macedonian Tea Moderna and Danish ALT for Damerne.
Other publications range from Adventist Review and conservative National Review to the Human Life Review, Henry James Review, and defunct American Mercury and
Insurgent49. Profiles include Rosie O’Donnell
</item 17>

<item 18>
Astrobiology Magazine
Astrobiology Magazine (exploring the solar system and beyond), or Astrobiology Mag, is an American NASA-sponsored international online popular science magazine
containing popular science content, which refers to articles for the general reader on science and technology subjects.

 The magazine reports on missions of NASA and other space agencies, as well as presents news of relevant research conducted by various institutions,
universities, and non-profit groups.

 In addition, the magazine provides a forum through which researchers and the general public can oversee the progress made in fields of study that are
associated with the science of astrobiology.

 According to Phys.org, the magazine has a "vast archive of stories covering a broad array of topics ... [and] covers science and nature topics relevant to
space, innovation and biology, with an emphasis on the existence, detection and exploration of life in the universe".

 The magazine was created by Helen Matsos, presently Chief Editor and Executive Producer, and began publication in 2000.
</item 18>

<item 19>
Lorin Thompson
Lorin Thompson, Lorin Hartwell Jr Thompson, (1911–1997), was a muralist, artist, and creator and illustrator of the character "Ranger Rick" for the National
Wildlife Federation's children's magazine, Ranger Rick.
</item 19>

<item 20>
Barry Ackerley headed Ackerley Group and owned the Seattle SuperSonics (1983–2001); he died after a stroke in 2011. Al Carter was an award-winning
Texas/Oklahoma sportswriter. André Laguerre led Sports Illustrated (1960–74) and introduced its Swimsuit Issue. Dick “Scoop” Gordon was a longtime sports
journalist. Cork fiddler John Murphy learned from his father. Galveston gang leader Johnny Jack N
</item 20>
=== END ITEM id=bf61ef3449ab8789 ===

=== ITEM id=ae195869bd2cfe95 ===
Gold sentences and facts:
Sentence 0: `` Bad Boys '' is a 1987 song by the Jamaican reggae band Inner Circle , which obtained high popularity in the United States after its re-release in 1993 , peaking at number 8 on the Billboard Hot 100 and number 7 on the Top 40 Mainstream . It is well known as the opening theme to the U.S. TV show Cops .
  Fact 0.0: Bad Boys is a 1987 song.
  Fact 0.1: Bad Boys is a song by the Jamaican reggae band Inner Circle.
  Fact 0.2: Bad Boys obtained high popularity in the United States after its re-release in 1993.
  Fact 0.3: Bad Boys peaked at number 8 on the Billboard Hot 100.
  Fact 0.4: Bad Boys peaked at number 7 on the Top 40 Mainstream.
  Fact 0.5: Bad Boys is well known as the opening theme to the U.S. TV show Cops.

Retrieved items:
<item 1>
The Partridge Family
More than one song was used as the theme song . Season 1 episodes feature the song `` When We 're Singin ' '' , which was replaced in subsequent seasons with ``
C'mon Get Happy '' . `` Five of us , and Mom working all day , we knew we could help her if our music would pay , Danny got Reuben to sell our song , and it
really came together when Mom sang along ... '' ( from `` When We 're Singin ' '' ) Later , under Farrell 's direction , the new version had new lyrics sung to
the `` When We 're Singin ' '' tune . With the new chorus finalized , `` C'mon Get Happy '' showcased the new verse : `` We had a dream , we 'd go travelin '
together , We 'd spread a little lovin ' then we 'd keep movin ' on .
</item 1>

<item 2>
Bad Boys (Inner Circle song)
Chart performance ( edit ) Weekly charts ( edit ) Year Chart Peak position 1991 Finland ( Suomen virallinen lista ) Norway ( VG - lista ) Sweden (
Sverigetopplistan ) Australia ( ARIA ) 25 Austria ( Ö3 Austria Top 40 ) 21 Canada Top Singles ( RPM ) 19 Germany ( Official German Charts ) 35 Ireland ( IRMA )
26 New Zealand ( Recorded Music NZ ) 5 UK Singles ( Official Charts Company ) 52 US Billboard Hot 100 8 US Billboard Hot Dance Music / Maxi - Singles Sales 15
US Billboard Hot R&B Singles 58 US Billboard Rhythmic Top 40 27 US Billboard Top 40 Mainstream 7 2006 US Billboard Hot Ringtones 10 2007 US Billboard Hot
Ringtones 20 Year - end charts ( edit ) Chart ( 1993 ) Rank New Zealand ( Recorded Music NZ ) 15 US Billboard Hot 100 69 In popular culture ( edit ) `` Bad Boys
'' was selected as the theme song to Cops because a field producer for the show happened to be a fan of Inner Circle .
</item 2>

<item 3>
Jack McCoy
( hide ) Law & Order Characters Police Sgt . Max Greevey Sgt . Phil Cerreta Lennie Briscoe Joe Fontana Ed Green Cyrus Lupo Mike Logan Rey Curtis Nick Falco Nina
Cassady Kevin Bernard Captain Donald Cragen Lieutenant Anita Van Buren District attorneys Benjamin Stone Jack McCoy Michael Cutter Paul Robinette Claire Kincaid
Jamie Ross Abbie Carmichael Serena Southerlyn Alexandra Borgia Connie Rubirosa Adam Schiff Nora Lewin Arthur Branch Recurring characters Elizabeth Olivet , Ph.
D . Emil Skoda , M.D. Elizabeth Rodgers , M.D.
</item 3>

<item 4>
Law & Order: Special Victims Unit
Law & Order : Special Victims Unit - Wikipedia Law & Order : Special Victims Unit Jump to : navigation , search For the current season , see Law & Order :
Special Victims Unit ( season 19 ) . Law & Order : Special Victims Unit Also known as Law & Order : SVU SVU Genre Police procedural Legal drama Thriller Created
by Dick Wolf Starring Christopher Meloni Mariska Hargitay Richard Belzer Dann Florek Michelle Hurd Stephanie March Ice - T B.D. Wong Diane Neal Tamara Tunie
Adam Beach Michaela McManus Danny Pino Kelli Giddish Raúl Esparza Peter Scanavino Opening theme Theme of Law & Order : Special Victims Unit Composer ( s ) Mike
Post Country of origin United States Original language ( s ) English No. of seasons 19 No. of episodes 421 ( list of episodes ) Production Executive producer (
s ) Dick Wolf Robert Palm ( season 1 ) David J.
</item 4>

<item 5>
Law & Order: Special Victims Unit
Commanding officers Donald Cragen Olivia Benson Assistant District Attorneys Alexandra Cabot Casey Novak Kim Greylek Rafael Barba Doctors George Huang Melinda
Warner Other characters Barry Moredock Brian Cassidy Elizabeth Donnelly Michael Cutter Sonya Paxton Jack McCoy Seasons Episodes Season 1 5 6 7 8 9 10 11 12 13
14 15 16 17 18 19 Notable episodes `` Payback '' `` 911 '' `` Authority '' `` Cold '' `` Zebras '' `` Behave '' `` Smoked '' `` Scorched Earth '' `` Justice
Denied '' `` Father Dearest '' `` Rhodium Nights '' `` Lost Reputation '' `` Above Suspicion '' `` Acceptable Loss '' `` Manhattan Vigil '' `` Comic Perversion
'' `` Glasgowman 's Wrath '' `` Chicago Crossover '' See also Cast members Awards and nominations Law & Order franchise Chicago franchise Chicago Fire
Characters Matthew Casey Kelly Severide Episodes Season 1 5 6 Chicago P.D.
</item 5>

<item 6>
Blue Bloods (season 5)
Danny hears a waitress who sounds like one of the robbers . He later visits the woman 's husband and find he has no legs and is also suffering from traumatic
brain injury the result of combat . He tells the detectives he has had numerous delays in approval for treatment from the Veteran 's Administration , but that
his wife was able to come up with $100,000 in a `` fundraiser '' . Danny and Maria realize the bank robbery was the `` fundraiser '' , but they do not let on
the soldier . Danny also finds out the woman was cheating on her husband , he gets photographic proof and he uses it as leverage to get her to confess . Each
member of the group ultimately receives five years in prison , while Danny and Frank are able to pull some strings with the VA to get the soldier treated
immediately . Meanwhile , the work of a guerilla street artist named Spanky ( in the vein of Banksy ) is causing public scares in the form of pop - ups that
emerge from unattended bags . This creates a rift between Garrett and Gormley on how to treat these actions while maintaining the image of the NYPD .
</item 6>

<item 7>
Stranger Things
The show 's theme is based on an unused work Stein composed much earlier that ended up in the library of work they shared with the production staff , who
thought that with some reworking would be good for the opening credits . In addition to original music , Stranger Things features period music from artists
including The Clash , Joy Division , Toto , New Order , The Bangles , Foreigner , Echo and the Bunnymen , Peter Gabriel , and Corey Hart , as well as excerpts
from Tangerine Dream , John Carpenter , and Vangelis . In particular , The Clash 's `` Should I Stay or Should I Go '' was specifically picked to play at
pivotal moments of the story , such as when Will is trying to communicate with Joyce from the Upside Down . Soundtracks Stranger Things ' original soundtrack ,
consisting of 75 songs from Stein and Dixon split across two volumes , was released by Lakeshore Records . Digital release and streaming options were released
on August 10 and 19 , 2016 for the two volumes , respectively , while retail versions were available on September 16 and 23 , 2016 .
</item 7>

<item 8>
Jack McCoy
Episode 8 . November 29 , 1995 . NBC . Jump up ^ `` Thrill '' . Law & Order . Season 8 . Episode 1 . September 24 , 1997 . NBC . Jump up ^ `` Under God '' . Law
& Order . Season 13 . Episode 12 . February 5 , 2003 . NBC . Jump up ^ `` Listing for `` Confidential '' `` . The Futon Critic ( Press release ) . NBC Universal
. February 19 , 2010 . ^ Jump up to : Tucker , Ken . `` TV : Sam Waterston 's bark keeps giving Law & Order its bite '' , Entertainment Weekly 1026 ( December
19 , 2008 ) : 49 . ( hide ) Law & Order Characters Police Sgt . Max Greevey Sgt .
</item 8>

<item 9>
Like a Boss
Banks , however , claims that he has yet to see any sort of a royalty for the song . Another track from the duo was later featured on the band 's 2011 album
Turtleneck & Chain in the song `` Shy Ronnie 2 : Ronnie & Clyde . '' Censorship ( edit ) This section does not cite any sources . Please help improve this
section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2015 ) ( Learn how and when to remove this
template message ) On the NBC version of this digital short , the part where Andy has a gun in his mouth and whines , `` Oh fuck , man , I ca n't fuckin ' do it
. Shit ! '' had the shot of Andy with the gun in his mouth shortened and redubbed the line to , `` Oh crap , man , I ca n't effin ' do it . Ugh ! ! ''
References ( edit ) Jump up ^ Van Dril , Eric ( 5 April 2009 ) . `` ' SNL ' Digital Short : ' Like A Boss ' ( With Video ) '' .
</item 9>

<item 10>
Bad Boys (Inner Circle song)
It is well known as the opening theme to the U.S. TV show Cops . Contents ( hide ) 1 History 2 Chart performance 2.1 Weekly charts 2.2 Year - end charts 3 In
popular culture 4 See also 5 References 6 External links History ( edit ) The song was originally released in 1987 on the album One Way and obtained minor
airplay and poor sales . However , in 1992 , it was also included on the Bad to the Bone album , and the song was released as a single in 1993 , after the
unexpected success of their previous international hit single `` Sweat ( A La La La La Long ) '' . `` Bad Boys '' reached number 52 in the United Kingdom and
number 8 in the United States ; in the latter territory , it was certified Gold and sold 600,000 copies . The song was also released as B - side on Inner Circle
's 1992 single `` Sweat ( A La La La La Long ) '' . The song was also released as a single in mid-1991 in Norway ; it peaked at number one for three weeks .
</item 10>
=== END ITEM id=ae195869bd2cfe95 ===

=== ITEM id=9e712cf8d77225be ===
Gold sentences and facts:
Sentence 0: The 1993 Tehran mid-air collision occurred just outside the Iranian capital city of Tehran on Monday, February 8, 1993, killing all 133 people on board both aircraft involved—an Iran Air Tours Tupolev Tu-154M, registered EP-ITD, and an Islamic Republic of Iran Air Force (IRIAF) Sukhoi Su-24 attack aircraft.
  Fact 0.0: The 1993 Tehran mid-air collision occurred just outside the Iranian capital city of Tehran.
  Fact 0.1: The collision occurred on Monday, February 8, 1993.
  Fact 0.2: The collision killed all 133 people on board both aircraft involved.
  Fact 0.3: One aircraft involved was an Iran Air Tours Tupolev Tu-154M, registered EP-ITD.
  Fact 0.4: The other aircraft involved was an Islamic Republic of Iran Air Force (IRIAF) Sukhoi Su-24 attack aircraft.
Sentence 1: Iran Air Tours is an airline based in Tehran, Iran.
  Fact 1.0: Iran Air Tours is an airline.
  Fact 1.1: Iran Air Tours is based in Tehran, Iran.

Retrieved items:
<item 1>
Iran Air Tours
Iran Air Tours is an airline based in Tehran, Iran.

 The airline mainly operates under the English name Iran Airtour (i.e. without the plural "s") as written in Persian (Persian: ایران ایر تور‎ ‎ ).

 This error is due to confusion between different pluralization rules in English and Persian.

 Iran Air Tours was established as a subsidiary of Iran Air and operates scheduled domestic services and international services in the Middle East as well as
Eastern Europe, as well as charter services.
</item 1>

<item 2>
1948 Northwood mid-air collision
The 1948 Northwood mid-air collision took place on 4 July at 15:03 when a Douglas DC-6 of Scandinavian Airlines System (SAS) and an Avro York C.1 of the Royal
Air Force (RAF) collided in mid-air over Northwood in London, UK.

 All thirty-nine people aboard both aircraft were killed.

 It was SAS's first fatal aviation accident and was at the time the deadliest civilian aviation accident in the UK.

 It is still the deadliest mid-air collision in British history.
</item 2>

<item 3>
1993 Tehran mid-air collision
The 1993 Tehran mid-air collision occurred just outside the Iranian capital city of Tehran on Monday, February 8, 1993, killing all 133 people on board both
aircraft involved—an Iran Air Tours Tupolev Tu-154M, registered EP-ITD, and an Islamic Republic of Iran Air Force (IRIAF) Sukhoi Su-24 attack aircraft.
</item 3>

<item 4>
1993 Auckland mid-air collision
The 1993 Auckland mid-air collision was an aircraft accident in New Zealand.

 It occurred on 26 November 1993, when two aircraft operated by Airwork, under contract to the New Zealand Police, collided and crashed in central Auckland.

 The mid-air collision of the Aérospatiale TwinStar helicopter and Piper Archer aeroplane resulted in the deaths of all four occupants – a civilian Airwork
pilot on each aircraft and two New Zealand Police officers on the helicopter.

 The accident occurred in daylight with excellent visibility, in uncontrolled airspace (class G), with both aircraft flying under visual flight rules.

 Both the helicopter and aeroplane were operated by Airwork (NZ), and working under contract to the New Zealand Police at the time of the accident.
</item 4>

<item 5>
Baghdad Airport Road
The Baghdad Airport Road is a 12-kilometer (7.5 mi) stretch of highway in Baghdad, Iraq linking the Green Zone, a heavily fortified area at the center of
Baghdad, to Baghdad International Airport (BIAP).

 It also links different parts of Baghdad to the Airport and connects neighboring areas to each other.

 It became prominent after the 2003 invasion of Iraq following its capture by the Coalition Forces.

 Although it was commonly referred to by the military Main Supply Route (MSR) designation "Route Irish", the route from the International Zone to the airport
stretches over two MSRs: Route Aeros, the section leading into and out of the International Zone, and Route Irish, which stretches east from the airport, then
turns south (past the junction with Route Aeros) to a junction with Highway 1 (MSR Tampa).
</item 5>

<item 6>
1963 Aeroflot Tupolev Tu-124 Neva river ditching
The 1963 Aeroflot Tupolev Tu-124 Neva river ditching was a water landing by a Tupolev Tu-124 of the Soviet state airline "Aeroflot" (Moscow division).

 The aircraft took off from Tallinn-Ülemiste Airport (TLL) at 08:55 on 21 August with 45 passengers and 7 crew on board.

 The aircraft (registration number SSSR-45021) was built in 1962 and was scheduled to fly to Moscow–Vnukovo (VKO) under the command of 27-year-old captain
Victor Mostovoy.

 After takeoff the nose gear did not retract.

 Ground control diverted the flight to Leningrad (LED) – because of fog at Tallinn.
</item 6>

<item 7>
1965 Carmel mid-air collision
The 1965 Carmel mid-air collision occurred on December 4, 1965, when Eastern Air Lines Flight 853 (N6218C), a Lockheed Super Constellation en route from Boston
Logan International Airport to Newark International Airport, collided in mid-air with Trans World Airlines Flight 42 (N748TW), a Boeing 707-131B en route from
San Francisco International Airport to John F. Kennedy International Airport, over Carmel, New York, United States.
</item 7>

<item 8>
Sita Air Flight 601
Sita Air Flight 601 (ST601) was a Nepalese domestic passenger flight, operated by Sita Air, a Nepalese airliner with a Dornier 228 from Tribhuvan International
Airport in Nepal's capital Kathmandu to Tenzing-Hillary Airport in Lukla, a popular tourist city in Nepal famous for trekking.

 On 28 September 2012, the Dornier Do 228 registered as 9N-AHA crashed while conducting an emergency landing to Kathmandu shortly after take off, killing all 19
people on board.

 Reports suggest that Flight 601 suffered a bird strike while taking off.

 Subsequent loss of control caused the plane to crash.

 It was the second deadliest air accident to occur in Nepal in 2012, and the last of at least ten fatal crashes since 2002.
</item 8>

<item 9>
United Airlines Flight 736
United Airlines Flight 736 was a daily U.S. transcontinental passenger flight operated by United Airlines that crashed on April21, 1958, following a mid-air
collision.

 The aircraft assigned to Flight 736, a Douglas DC-7 airliner carrying 47 persons, was flying at cruise altitude above Clark County, Nevada, en route to a
stopover at Denver, Colorado, when it was struck by a United States Air Force fighter jet crewed by two pilots.

 The collision occurred at 8:30 a.m. in clear weather within a major commercial airway; both aircraft fell out of control from 21000 ft and crashed into
unpopulated desert terrain southwest of Las Vegas, Nevada.
</item 9>

<item 10>
Bukovyna Airlines
Bukovyna Airlines, also known as Bukovyna Aviation Enterprise, is a charter airline based in Chernivtsi, Ukraine, operating chartered passenger flights out of
Chernivtsi International Airport.

 The company was founded in 1999.

 In 2013 Bukovyna was one of two Ukrainian airlines that had sanctions imposed against them by the US government.

 Bukovyna Airlines was hit with sanctions because it was leasing its US-built McDonnell Douglas MD-80 series aircraft to Iranian airlines Mahan Air and Iran
Air.

 The Iranian airlines were themselves under sanction by the US government.
</item 10>

<item 11>
Adel Ferdosipour
Adel Ferdosipour (Persian:عادل فردوسی پور ; born 2 October 1974), is an Iranian journalist, translator,university teacher, football commentator and television
show host and producer.

 He is the host and producer of the popular TV show "Navad" ("ninety" in Persian language, referencing the standard duration of an association football match).

 The TV show "Navad" has been on air for 19 years now.

 His parents are from Rafsanjan, a city in Kerman Province.

 He is an alumnus of Sharif University of Technology and PHD student of media management at University of Tehran and also a lecturer of professional language.

 Adel is a close friend of Ali Daei as they both attended the same university.

 He is a member and the captain of celebrities team in Iran.
</item 11>

<item 12>
Inter Island Airways
Inter Island Airways (also known as "Inter Island Air") is a South Pacific regional airline based in Pago Pago, American Samoa.

 Inter Island Airways operates passenger and cargo flights in and between American Samoa, Independent Samoa and to neighboring Pacific island countries.

 Its main base of operations is at Pago Pago International Airport.
</item 12>

<item 13>
Atlantic Southeast Airlines Flight 2311
Atlantic Southeast Airlines Flight 2311 was a regularly scheduled commuter flight from Hartsfield–Jackson Atlanta International Airport to Glynco Jetport (since
renamed Brunswick Golden Isles Airport) in Brunswick, Georgia on April 5, 1991.

 The flight, operated using a twin-turboprop Embraer EMB 120 Brasilia, crashed just north of Brunswick while approaching the airport for landing.

 All 23 people aboard the plane were killed, including passengers Sonny Carter and John Tower.

 Four years later, another Embraer Brasilia of ASA crashed in the Georgia countryside in similar circumstances, with nine fatalities.
</item 13>

<item 14>
Charkhi Dadri mid-air collision
The Charkhi Dadri mid-air collision occurred on 12 November 1996 over the village of Charkhi Dadri, to the west of New Delhi, India.

 The aircraft involved were a Saudi Arabian Airlines Boeing 747-100B en route from Delhi to Dhahran, Saudi Arabia, and a Kazakhstan Airlines Ilyushin Il-76 en
route from Chimkent, Kazakhstan, to Delhi.

 The crash killed all 349 people on board both planes, making it the world's deadliest mid-air collision, the deadliest aviation accident to occur in India, and
the third-deadliest aircraft accident in the history of aviation, behind only the Tenerife airport disaster and Japan Airlines Flight 123.
</item 14>

<item 15>
1955 Cincinnati mid-air collision
The 1955 Cincinnati mid-air collision occurred on January 12, 1955, when a Trans World Airlines Martin 2-0-2 on takeoff from Boone County Airport (now the
Cincinnati/Northern Kentucky International Airport) collided in mid-air with a privately owned Douglas DC-3 that had entered the airport's control space without
proper clearance.

 There were no survivors.
</item 15>

<item 16>
US Airways Flight 1549
US Airways Flight 1549 was an Airbus A320-214 which, three minutes after takeoff from New York City's LaGuardia Airport on January 15, 2009, struck a flock of
Canada geese just northeast of the George Washington Bridge and consequently lost all engine power.

 Unable to reach any airport, pilots Chesley Sullenberger and Jeffrey Skiles glided the plane to a ditching in the Hudson River off Midtown Manhattan.

 All 155 people aboard were rescued by nearby boats and there were few serious injuries.
</item 16>

<item 17>
Graph query row:
organization: Iran Air Tours
city: Tehran
</item 17>

<item 18>
Ta'if Regional Airport
Ta'if Regional Airport (IATA: TIF, ICAO: OETF) is an airport in Ta'if, Saudi Arabia.

 Despite its name, it also offers many international flights as well.

 The airport is located 30 km to the east of Taif and 70 km from Mecca.

 The airport is considered important in Saudi aviation history as it witnessed the first landing of Ibn Saud's plane, founder of the Kingdom.

 It was converted to a regional airport in 2009 when GACA allowed international airlines to operate at the airport as the city's population was increasing and
to reduce pressure on the three main airports at the time.

 Despite being named as a "Regional" airport, the airport actually has international flights destinations in half a dozen countries outside of Saudi Arabia.
</item 18>

<item 19>
Traffic collision avoidance system
A traffic collision avoidance system or traffic alert and collision avoidance system (both abbreviated as TCAS, and pronounced tee-kas) is an aircraft collision
avoidance system designed to reduce the incidence of mid-air collisions between aircraft.

 It monitors the airspace around an aircraft for other aircraft equipped with a corresponding active transponder, independent of air traffic control, and warns
pilots of the presence of other transponder-equipped aircraft which may present a threat of mid-air collision (MAC).

 It is a type of airborne collision avoidance system mandated by the International Civil Aviation Organization to be fitted to all aircraft with a maximum
take-off mass (MTOM) of over 5700 kg or authorized to carry more than 19 passengers.

 CFR 14, Ch I, part 135 requires that TCAS I is installed for aircraft with 10-30 passengers and TCAS II for aircraft with more than 30 passengers.
</item 19>

<item 20>
Stepanakert Airport
Stepanakert Airport (Armenian: Ստեփանակերտի Օդանավակայան ), is an airport in Khojaly, near Stepanakert, the capital city of the "de facto" independent Republic
of Artsakh (NKR) which is an internationally recognized part of Azerbaijan.

 The airport has been under the control of the Republic of Artsakh since 1992.

 Flights ceased to take place with the escalation of the Nagorno-Karabakh War in 1990.

 As the airport lies within the internationally recognized borders of Azerbaijan, and the current government is unrecognized, there are no codes for the airport
in the official IATA list.
</item 20>
=== END ITEM id=9e712cf8d77225be ===

=== ITEM id=7bd2b2f04f9018b3 ===
Gold sentences and facts:
Sentence 0: The following season , a cancerous desmoid tumor was found in Dravecky 's pitching arm . On October 7 , 1988 , he underwent surgery , which removed half of the deltoid muscle in his pitching arm and froze the humerus bone in an effort to eliminate all of the cancerous cells . Doctors advised Dravecky to wait until 1990 to pitch again , but Dravecky was determined to pitch in 1989 . By July 1989 , he was pitching in the minors , and on August 10 , he made a highly publicized return to the major leagues , pitching eight innings and defeating Cincinnati 4 -- 3 . In his following start , five days later in Montreal , Dravecky pitched three no - hit innings , but in the fifth inning , he felt a tingling sensation in his arm . In the sixth inning , he started off shaky , allowing a home run to the leadoff batter and then hitting the second batter , Andrés Galarraga . Then , on his first pitch to Tim Raines , his humerus bone snapped ; the sound of it breaking could be heard throughout the stadium . Dravecky collapsed on the mound . He 'd suffered a clean break midway between his shoulder and elbow , ending his season .
  Fact 0.0: The following season, a cancerous desmoid tumor was found in Dravecky's pitching arm.
  Fact 0.1: On October 7, 1988, Dravecky underwent surgery.
  Fact 0.2: The surgery removed half of the deltoid muscle in Dravecky's pitching arm.
  Fact 0.3: The surgery froze the humerus bone in Dravecky's pitching arm in an effort to eliminate all of the cancerous cells.
  Fact 0.4: Doctors advised Dravecky to wait until 1990 to pitch again.
  Fact 0.5: Dravecky was determined to pitch in 1989.
  Fact 0.6: By July 1989, Dravecky was pitching in the minors.
  Fact 0.7: On August 10, Dravecky made a highly publicized return to the major leagues.
  Fact 0.8: In that return, Dravecky pitched eight innings and defeated Cincinnati 4-3.
  Fact 0.9: In his following start, five days later in Montreal, Dravecky pitched three no-hit innings.
  Fact 0.10: In the fifth inning of that start, Dravecky felt a tingling sensation in his arm.
  Fact 0.11: In the sixth inning, Dravecky started off shaky.
  Fact 0.12: In the sixth inning, Dravecky allowed a home run to the leadoff batter.
  Fact 0.13: In the sixth inning, Dravecky hit the second batter, Andrés Galarraga.
  Fact 0.14: On his first pitch to Tim Raines, Dravecky's humerus bone snapped.
  Fact 0.15: The sound of the bone breaking could be heard throughout the stadium.
  Fact 0.16: Dravecky collapsed on the mound.
  Fact 0.17: Dravecky suffered a clean break midway between his shoulder and elbow.
  Fact 0.18: The broken bone ended Dravecky's season.

Retrieved items:
<item 1>
2017 World Series
J. Pierzynski Harold Reynolds Frank Robinson Ken Singleton John Smoltz Jeff Torborg Tom Verducci Guest commentators Bret Boone David Cone Terry Francona Luis
Gonzalez Ozzie Guillén Al Leiter David Ortiz A.J. Pierzynski Lou Piniella Jimmy Rollins Nick Swisher Field reporters Erin Andrews Curt Menefee Chris Myers Ken
Rosenthal Studio hosts Greg Amsinger Kevin Burkhardt Chip Caray Brian Kenny Keith Olbermann Patrick O'Neal Chris Rose Rob Stone Jeanne Zelasko Studio analysts
Eric Byrnes Keith Hernandez Raúl Ibañez Gabe Kapler Kevin Kennedy Kevin Millar C.J. Nitkowski Dan Plesac Billy Ripken Pete Rose Mark Sweeney Frank Thomas Mitch
Williams Dontrelle Willis Dave Winfield Lore The Flip Play ( 2001 ) Steve Bartman ( 2003 ) Yankees -- Red Sox rivalry The 53 - Minute 7th Inning ( 2015 )
Regular season 1998 Major League Baseball home run record chase Philip Humber 's perfect game ( 2012 ) World Series games The Last Night of the Yankee Dynasty (
2001 ) Game 6 of the 2011 World Series Walk -
</item 1>

<item 2>
Houston Astros
The starting rotation would feature Roy Oswalt and Brandon Backe as numbers one and two . Wandy Rodríguez , Chacón and Chris Sampson rounded out the bottom
three slots in the rotation . Woody Williams had retired after a 0 -- 4 spring training and Jason Jennings was now with Texas . On the other side of the roster
, the Astros would start without Kazuo Matsui , who was on a minor league rehab assignment after a spring training injury . The Astros regressed in 2008 and
2009 , finishing with records of 86 -- 75 and 74 -- 88 , respectively . Manager Cecil Cooper was fired after the 2009 season . 2010 -- 2014 : 100 - loss seasons
, move to the AL West and rebuilding ( edit ) The 2010 season was the first season as Astros manager for Brad Mills , who was previously the bench coach of the
Boston Red Sox . The Astros struggled throughout a season that was marked by trade - deadline deals that sent longtime Astros to other teams . On July 29 , the
Astros ' ace starting pitcher , Roy Oswalt , was dealt to the Philadelphia Phillies for J.A.
</item 2>

<item 3>
Houston Astros
Surgery was done to save his life , but the Astros had lost their ace pitcher after a 10 -- 4 start with a stingy 1.89 ERA . Richard attempted a comeback , but
would never again pitch a big league game . After the loss of Richard and some offensive struggles , the Astros slipped to third place in the division behind
the Dodgers and the Reds . They bounced back to first with a ten - game winning streak , but the Dodgers had regained a two - game lead when they arrived in
Houston on September 9 . The Astros won the first two games of that series and the two teams were tied for the division lead . The Astros held a three - game
lead over the Dodgers with three games left in the season against the Dodgers . The Dodgers swept the series games , forcing a one - game playoff the next day .
The Astros would however win the one - game playoff 7 - 1 , and advance to their first post-season . The team would face the Philadelphia Phillies in the 1980
National League Championship Series . The Phillies sent out Steve Carlton in game one of the NLCS after a six - hour flight the night before .
</item 3>

<item 4>
Dave Dravecky
Crisis and comeback ( edit ) The following season , a cancerous desmoid tumor was found in Dravecky 's pitching arm . On October 7 , 1988 , he underwent surgery
, which removed half of the deltoid muscle in his pitching arm and froze the humerus bone in an effort to eliminate all of the cancerous cells . Doctors advised
Dravecky to wait until 1990 to pitch again , but Dravecky was determined to pitch in 1989 . By July 1989 , he was pitching in the minors , and on August 10 , he
made a highly publicized return to the major leagues , pitching eight innings and defeating Cincinnati 4 -- 3 . In his following start , five days later in
Montreal , Dravecky pitched three no - hit innings , but in the fifth inning , he felt a tingling sensation in his arm . In the sixth inning , he started off
shaky , allowing a home run to the leadoff batter and then hitting the second batter , Andrés Galarraga .
</item 4>

<item 5>
Surgery saved Astros ace J.R. Richard’s life, but ended his major-league career after a 10–4 start with a 1.89 ERA. Houston fell to third, then surged back into
contention with a ten-game winning streak. After a tight race with the Dodgers, who swept their final three-game series, the teams met in a one-game playoff.
Houston won 7–1 to reach its first postseason, facing Philadelphia in the 1980 NLCS; the Phillies started
</item 5>

<item 6>
2017 World Series
This was the first time since the 2001 World Series and 2002 World Series that back - to - back Fall Classics had a Game 7 . The starting pitchers for this game
were the same as in the third game : McCullers and Darvish . Springer doubled to open the game and scored the first run on an error by Bellinger , which allowed
Bregman to reach second base . Bregman stole third base and scored on an Altuve groundout . McCann scored the next inning on a groundout hit by the pitcher
McCullers . Springer hit a two - run home run , his fifth of the series , tying Reggie Jackson and Chase Utley for most home runs in a single World Series and
setting a new record with 29 total bases in any postseason series . As in Game 3 , Darvish lasted only ​ 1 ⁄ innings ( tying the shortest outing of his career )
and became the third pitcher with two starts of less than two innings in a World Series , and the first since Art Ditmar in the 1960 World Series .
</item 6>

<item 7>
2017 World Series
Game 1 : The ceremonial first pitch was thrown out by members of former Dodger Jackie Robinson 's family , including his widow Rachel . The game marked the 45th
anniversary of Robinson 's death , and the 2017 season was the 70th anniversary of his breaking of the baseball color line . Keith Williams Jr. , a gospel
singer , performed `` The Star - Spangled Banner '' , the national anthem . Game 2 : Fernando Valenzuela threw out the ceremonial first pitch to Steve Yeager ;
both were introduced by retired Dodgers broadcaster Vin Scully . Country music 's Brad Paisley performed the national anthem . Game 3 : Houston Texans defensive
end J.J. Watt , who had raised $37 million for Hurricane Harvey victims , threw out the first pitch . The ball was given to him by Astros ' Hall of Famer Craig
Biggio . The national anthem was performed by Texas Air National Guard Master Sergeant Promise Harris . Game 4 : Hailey Dawson , a seven - year - old girl from
Nevada , threw out the ceremonial first pitch using a 3D printed hand . The national anthem was performed by the Houston Police Department Quartet .
</item 7>

<item 8>
2005 World Series
Trailing 7 - 5 , Houston tried to rally with the tying runs on first and third and two outs after a Uribe error . Game 2 starter Mark Buehrle earned the save
for winning pitcher Dámaso Marte when Everett popped out , bringing Chicago one game closer to its first championship in 88 years . Buehrle became the first
pitcher to start a game in the Series and save the next one since Bob Turley of the Yankees in the 1958 World Series . Many records were set or tied besides
time and innings : The teams combined to use 17 pitchers ( nine for the White Sox , eight for the Astros ) , throwing a total of 482 pitches , and walking 21
batters ( a dozen by Chicago , nine by Houston ) ; 43 players were used ( the White Sox used 22 and the Astros used 21 ) , and 30 men were left on base ( 15 for
each team ) , all new high - water marks in Fall Classic history . Scott Podsednik set a new all - time record with eight official at - bats in this game .
</item 8>

<item 9>
In Game 3 of the 2005 World Series, Chicago beat Houston after Mark Buehrle—Game 2’s starter—earned the save by getting Everett to pop out with the tying runs
on base and two outs. Buehrle was the first pitcher since Bob Turley in 1958 to start one Series game and save the next. Chicago moved within one win of its
first title in 88 years. The game set or tied records for 17 pitchers, 482
</item 9>

<item 10>
Houston Astros
Happ and two minor league players . On July 31 , outfielder Lance Berkman was traded to the New York Yankees for minor leaguers Jimmy Paredes and Mark Melancon
. The Astros finished with a record of 76 - 86 . On July 30 , 2011 , the Astros traded OF Hunter Pence , the team 's 2010 leader in home runs , to the
Philadelphia Phillies . On July 31 , they traded OF Michael Bourn to the Atlanta Braves . On September 17 , the Astros clinched their first 100 - loss season in
franchise history , On September 28 , the Astros ended the season with an 8 -- 0 home loss to the St. Louis Cardinals . Cardinals pitcher Chris Carpenter
pitched a complete game , two - hit shutout in the game , enabling the Cardinals to win the National League Wild Card , where they went on to beat the Texas
Rangers in the World Series , with Lance Berkman being a key player in their championship victory . The Astros finished with a record of 56 -- 106 , the worst
single - season record in franchise history ( a record which would be broken the following season ) .
</item 10>

<item 11>
2005 World Series
In the White Sox half of the fourth , Joe Crede hit what turned out to be the game - winning home run . In the bottom of the eighth , Scott Podsednik hit a
triple with Pierzynski on second off of Russ Springer for an insurance run . Roger Clemens recorded his shortest World Series start , leaving after the second
inning with 53 pitches , including 35 for strikes , due to a sore hamstring that he had previously injured ( which had caused him to also miss his last regular
season start ) as the loss went to Wandy Rodríguez . José Contreras pitched seven innings , allowing three runs on six hits for the win . Before exiting ,
Contreras allowed a leadoff double by Willie Taveras with no outs . Neal Cotts entered the game in the top of the eighth inning . It marked the first time in
five games that the White Sox had gone to their bullpen . Cotts pitched ​ ⁄ innings before Bobby Jenks was called upon by manager Ozzie Guillén to relieve him .
Guillen signaled for the large pitcher by holding his arms out wide and then up high .
</item 11>

<item 12>
Dave Dravecky
Fred Anderson Johnny Antonelli Jesse Barnes Virgil Barnes Jim Barr Larry Benton Vida Blue Tom Bradley Madison Bumgarner John Burkett Matt Cain Mark Davis Phil
Douglas Dave Dravecky Shawn Estes Freddie Fitzsimmons Mark Gardner Rubén Gómez Harry Gumbert Atlee Hammaker Liván Hernández Al Holland Carl Hubbell Larry Jansen
Bob Knepper Mike Krukow Mark Leiter Tim Lincecum Bill Lohrman Sal Maglie Juan Marichal Rube Marquard Christy Mathewson Joe McGinnity Hugh McQuillan Cliff Melton
John Montefusco Terry Mulholland Art Nehf Gaylord Perry Rick Reuschel Kirk Rueter Rosy Ryan Jack Sanford Jason Schmidt Hal Schumacher Bill Swift Dummy Taylor
Jeff Tesreau Bill Voiselle Bill Walker Barry Zito VIAF : 77929919 LCCN : n89666209 Retrieved from `` https://en.wikipedia.org/w/index.
</item 12>

<item 13>
Dave Dravecky (born 1956) was a left-handed MLB pitcher for the San Diego Padres and San Francisco Giants, earning a 1983 All-Star selection. After joining the
Giants in 1987, he developed a cancerous tumor in his pitching arm and underwent surgery. He returned in 1989, but his arm broke during a game; cancer recurred,
ending his career. He retired with 64 wins, 57 losses, and a 3.13 ERA
</item 13>

<item 14>
Dave Dravecky
Then , on his first pitch to Tim Raines , his humerus bone snapped ; the sound of it breaking could be heard throughout the stadium . Dravecky collapsed on the
mound . He 'd suffered a clean break midway between his shoulder and elbow , ending his season . The Giants won the National League pennant in 1989 ( defeating
the Chicago Cubs in the NLCS in five games ) , and in the post-game celebration , Dravecky 's arm was broken a second time when he was running out to the mound
to celebrate . A doctor examining Dravecky 's x-rays noticed a mass in his arm , which turned out to be malignant . Dravecky 's cancer had returned , ending his
career . Eighteen days later , Dravecky retired from baseball with a 64 -- 57 record with 558 strikeouts and a 3.13 ERA in 1,062 2⁄3 innings . He won the 1989
Willie Mac Award honoring his spirit and leadership .
</item 14>

<item 15>
Dave Dravecky
1980 : Brett 1981 : Bench 1982 : Thornton 1983 : Knight 1984 : Robinson 1985 : Reuschel 1986 : Leonard 1987 : Molitor 1988 : Oester 1989 : Dravecky 1990 : Bream
1991 : Wegman 1992 : Lansford 1993 : Olerud 1994 : Dawson 1995 : Abbott 1996 : Vizquel 1997 : Davis 1998 : Cone 1999 : Casey 2000 : Giambi 2001 : Schilling 2002
: Salmon 2003 : Moyer 2004 : Hoffman 2005 : Biggio 2006 : Loretta 2007 : Sweeney 2008 : Lester 2009 : Teahen 2010 : Hudson 2011 : Butler 2012 : Zito 2013 :
Ibañez 2014 : Gordon 2015 : Wainwright 2016 : McGowan New York / San Francisco Giants Opening Day starting pitchers Red Ames Fred Anderson Johnny Antonelli
Jesse Barnes Virgil Barnes Jim Barr Larry Benton Vida Blue Tom Bradley Madison
</item 15>

<item 16>
Houston Astros
McMullen showed the city of Houston that he too wanted a winning team , signing nearby Alvin , Texas native Nolan Ryan to the first million - dollar - a-year
deal . Ryan had four career no - hitters already and had struck out 383 in one season . 1980 : on the brink ( edit ) Joe Morgan returned in 1980 . Now back in
Houston with two MVP awards and two World Series rings , Morgan wanted to help make the Astros a pennant winner . The 1980 pitching staff was one of the best
Houston ever had , with the fastball of Ryan , the knuckleball of Joe Niekro and the terrifying 6 ft 8 in frame of J.R. Richard . Teams felt lucky to face Ken
Forsch , who was a double - digit winner in the previous two seasons . Richard became the first Astros pitcher to start an All - Star game . After a medical
examination three days later , Richard was told to rest his arm and he collapsed during a July 30 workout . He had suffered a stroke after a blood clot in the
arm apparently moved to his neck and cut off blood flow to the brain .
</item 16>

<item 17>
2017 World Series
Morrow relieved Darvish and in the process became only the second pitcher to pitch in all seven games of a single World Series , joining Darold Knowles in the
1973 World Series . McCullers lasted only 2 ​ ⁄ innings himself ; he allowed three hits and hit a World Series record four batters . This was the first Game 7
in World Series history where neither starting pitcher got past the third inning . The Dodgers failed to score a run and left eight men on base through five
innings . Ethier , pinch hitting , scored Pederson on a single in the sixth inning for the Dodgers ' only run . They only had one hit in 13 chances with runners
in scoring position in the game . Kershaw pitched four scoreless innings of relief in the game , and in the process , he broke Orel Hershiser 's Dodgers
postseason record with his 33rd strikeout .
</item 17>

<item 18>
Joe Crede’s fourth-inning home run proved decisive for Chicago. José Contreras earned the win, pitching seven innings and allowing three runs on six hits;
Willie Taveras doubled to lead off the eighth before Contreras exited. Scott Podsednik added an insurance run with an eighth-inning triple. Roger Clemens made
his shortest World Series start, leaving after two innings and 53 pitches with a sore hamstring. Wandy Rodríguez took the loss. Neal Cotts and Bobby Jen
</item 18>

<item 19>
The Astros declined Jeff Bagwell’s 2007 option, ending his 15-year career; Roger Clemens and Andy Pettitte became free agents. Houston traded Willy Taveras,
Taylor Buchholz and Jason Hirsh for Jason Jennings and Miguel Asencio; the deal proved unfavorable as Jennings struggled while Taveras and Hirsh developed.
Hunter Pence debuted in April 2007, amid a 10-game losing streak. Injuries and rotation changes followed. Houston finished 86–
</item 19>

<item 20>
Houston Astros
Name Position Date retired 5 Bagwell , Jeff Jeff Bagwell 1B , Coach August 26 , 2007 7 Biggio , Craig Craig Biggio C , OF , 2B August 17 , 2008 24 Wynn , Jimmy
Jimmy Wynn OF June 25 , 2005 25 Cruz , José José Cruz OF , Coach October 3 , 1992 32 Umbricht , Jim Jim Umbricht April 12 , 1965 33 Scott , Mike Mike Scott
October 3 , 1992 34 Ryan , Nolan Nolan Ryan September 29 , 1996 40 Wilson , Don Don Wilson April 13 , 1975 49 Dierker , Larry Larry Dierker P , Manager May 19 ,
2002 42 Robinson , Jackie Jackie Robinson All MLB April 15 , 1997 The number 42 is retired by Major League Baseball in honor of Jackie Robinson . Source : Out
of circulation , but not retired ( edit ) 57 : Has not been reissued since former Astros pitcher Darryl Kile died as an active player with the St. Louis
Cardinals in 2002 .
</item 20>
=== END ITEM id=7bd2b2f04f9018b3 ===

=== ITEM id=700162fd456b40aa ===
Gold sentences and facts:
Sentence 0: Catcha Lake is a Canadian lake located in the central part of Nova Scotia's Halifax Regional Municipality.
  Fact 0.0: Catcha Lake is a Canadian lake
  Fact 0.1: Catcha Lake is located in the central part of Nova Scotia's Halifax Regional Municipality
Sentence 1: The Hedley Mascot Mine was a gold mine in Hedley, British Columbia, Canada.
  Fact 1.0: The Hedley Mascot Mine was a gold mine
  Fact 1.1: The Hedley Mascot Mine was in Hedley, British Columbia, Canada

Retrieved items:
<item 1>
Tweed Volcano
Tweed Volcano is a partially eroded Early Miocene shield volcano located in northeastern New South Wales, which formed when this region of Australia passed over
the East Australia hotspot around 23 million years ago.

 Mount Warning, Lamington Plateau and the Border Ranges between New South Wales and Queensland are among the remnants of this volcano that was originally over
100 km in diameter and nearly twice the height of Mount Warning today, at 1156 m .

 Despite its size, Tweed Volcano was not a supervolcano; other shield volcanoes - such as on Hawaii - are much larger.

 In the 23 million years since the volcano was active, erosion has been extensive, forming a large erosion caldera around the volcanic plug of Mount Warning.

 Its erosion caldera is the largest in the Southern Hemisphere.
</item 1>

<item 2>
Electoral district of Bass
The Electoral district of Bass is an electoral district of the Victorian Legislative Assembly.

 It covers an area of 1,383 sqkm south east of Melbourne, stretching from outer suburban Pakenham through rural areas to the coast at Inverloch and Phillip
Island.

 It includes the towns of Bass, Cape Patterson, Corinella, Cowes, Grantville, Inverloch, Kilcunda, Koo Wee Rup, Lang Lang, Rhyll, San Remo, Ventnor, Wonthaggi,
and part of suburban Pakenham.

 It lies within the Eastern Victoria Region of the upper house, the Legislative Council.
</item 2>

<item 3>
Hedley Mascot Mine
The Hedley Mascot Mine was a gold mine in Hedley, British Columbia, Canada.

 Gold was first discovered in the Nickel Plate Mountain area in 1897 and several small mines were developed over the years.

 The Hedley Mascot Mine operated between 1936 and 1949 and was one of the most unusual mining operations in the world, being built entirely on the side of a
mountain, 5,000 feet above the town of Hedley or seven thousand feet above sea level.

 In the 1990s, the British Columbia government was going to burn the site down because it posed a safety risk, but the Minister of Tourism at the time
intervened and, in 1995, steps were taken to preserve the site as a Provincial Heritage resource.
</item 3>

<item 4>
Mulga Island
Mulga Island is a small island 3 nmi off the coast and 5 nmi northeast of Kirkby Head, Enderby Land in Antarctica.

 Plotted from air photos taken from ANARE (Australian National Antarctic Research Expeditions) aircraft in 1956.

 Mulga is the vernacular name for species of Acacia found in semi-desert areas of Australia.
</item 4>

<item 5>
Alpine National Park
The Alpine National Park is a national park located in the Central Highlands and Alpine regions of Victoria, Australia.

 The 646000 ha national park is located northeast of Melbourne.

 It is the largest National Park in Victoria, and covers much of the higher areas of the Great Dividing Range in Victoria, including Victoria's highest point,
Mount Bogong at 1986 m and the associated subalpine woodland and grassland of the Bogong High Plains.

 The park's north-eastern boundary is along the border with New South Wales, where it abuts the Kosciuszko National Park.

 On 7 November 2008 the Alpine National Park was added to the Australian National Heritage List as one of eleven areas constituting the Australian Alps National
Parks and Reserves.
</item 5>

<item 6>
Victor Diamond Mine
The Victor Diamond Mine is the first Canadian diamond mine located in Ontario, and De Beers' second diamond mine in Canada (after the Snap Lake Diamond Mine).

 It is located in the Northern Ontario Ring of Fire, in the James Bay Lowlands 90 km west of Attawapiskat in the remote northern part of the province.

 In June 2005, the Attawapiskat First Nation voted in favour (85.5%) of ratifying the Impact Benefit Agreement (IBA).

 Construction of the mine began in February 2006 which created 3200 positions; mining and operations will create around 400 permanent positions.

 The Victor Mine is an open-pit mine, with a processing plant, workshops, and an airstrip located on site.

 By 2013-2014 royalties collected from De Beers Victor Diamond Mine amounted to $226.

 At that time De Beers was continuing to pay off its "$1 billion investment to build the mine and from now until it closes, the company expects to pay tens of
millions of dollars in royalties."
</item 6>

<item 7>
Toorourrong Reservoir
Toorourrong Reservoir is a small water supply reservoir located on the southern slopes of the Great Dividing Range approximately 40 km north of Melbourne,
Victoria, Australia.

 The reservoir is formed by the Toorourrong Dam across the Plenty River, and an interbasin transfer.

 The dam is operated by Melbourne Water and the reservoir forms part of the Melbourne water supply system.

 Water from the Toorourrong Reservoir flows by aqueduct to the Yan Yean Reservoir.
</item 7>

<item 8>
Graph query row:
entity: Halifax Regional Municipality
relationship: LOCATED_IN
related: Nova Scotia
</item 8>

<item 9>
Catcha Lake
Catcha Lake is a Canadian lake located in the central part of Nova Scotia's Halifax Regional Municipality.
</item 9>

<item 10>
Hounsfield Heights/Briar Hill, Calgary
Hounsfield Heights/Briar Hill is an inner suburban neighbourhood in northwest Calgary, Alberta, Canada.

 Located north of the Hillhurst and West Hillhurst communities, the boundaries of the district are 16th Avenue N (Trans-Canada Highway)to the north; 14th Street
W to the east; Lane north of 7th Avenue N to 19th Street W and 8th Avenue N to the south; and Crowchild Trail, 12th Avenue N, Juniper Road, and 22nd Street W to
the west.

 Lions Park C-Train station is located within the community.

 The community is built on an escarpment and is popular for its views of downtown to the south and the Rocky Mountains to the west.
</item 10>

<item 11>
Wright-Hargreaves
The Wright-Hargreaves Mine is a gold mine located in Kirkland Lake, Ontario.

 In late July 1911, Bill Wright and his brother-in-law Ed Hargreaves discovered the first visible gold in what would later become the Kirkland Lake camp.

 In 1913 the No. 1 shaft was sunk to a depth of 85 feet.

 By the end of its production, the Wright-Hargreaves would be the deepest mine in the Kirkland Lake camp with workings at the 8200 foot level.

 The mine was in regular production between 1921 and 1965, with a total production of 4,821,296 ounces of gold at an average grade of 0.49 ounces per ton.
</item 11>

<item 12>
Hedley, British Columbia
Hedley is an unincorporated town in southern British Columbia, Canada, named after Robert R. Hedley, the manager of the Hall Smelter in Nelson.

 Hedley is located at the foot of Nickel Plate Mountain in the Similkameen.

 The town had a population of approximately 400 as of 2005.

 In the early 1900s, Hedley's population peaked over 1,000 people, primarily due to the gold mining industry.

 The Hedley Museum and the Mascot Mine Museum display artifacts and photographs from this era.
</item 12>

<item 13>
Graph query row:
entity: Catcha Lake
relationship: LOCATED_IN
related: Halifax Regional Municipality
</item 13>

<item 14>
Lake Shore Mine
The Lake Shore Mine is a gold mine located in Kirkland Lake, Ontario.

 In July 1912, Harry Oakes staked claims L-2605-6 which were in the lake itself and had reverted for non-performance of work.

 On September 6, 1912, he registered the transfer of claim L-1557 that Melville McDougall had staked for Oakes previously.

 On September 23, 1911, Harry Oakes registered the transfer of claim T-16635 from George Minaker and named the property Lake Shore.

 In production from 1918 to 1965, the mine produced almost 8.5 million ounces of gold and represented over a third of the gold produced in the entire camp.
</item 14>

<item 15>
Dry Fork Mine
The Dry Fork mine is a coal mine located 8 miles north of Gillette, Wyoming in the United States in the coal-rich Powder River Basin.

 The mine is an open pit mine that utilizes truck and shovel mining method to mine a low-sulfur, sub-bituminous coal that is used for domestic energy generation
and shipped to customers via railroad.

 In 2011, the mine is expected to begin supplying coal to the newly constructed Dry Fork power station that has been constructed adjacent to the mine.

 The mine is currently owned and operated by Western Fuels Association.
</item 15>

<item 16>
Graph query row:
entity: Hedley Mascot Mine
relationship: LOCATED_IN
related: Hedley
</item 16>

<item 17>
Beaconsfield, Victoria
Beaconsfield is a satellite suburb of Melbourne, Victoria, Australia, 46 km south-east of Melbourne's Central Business District, located within the Shire of
Cardinia local government area.

 Beaconsfield recorded a population of 6,714 at the 2016 Census.
</item 17>

<item 18>
Leviathan Mine
Leviathan Mine is a United States superfund site (CERCLIS ID: CAD98067685) at an abandoned open-pit sulfur mine located in Alpine County, California.

 The mine is located at on the eastern slope of the Sierra Nevada at about 7,000 ft elevation, 6 mi east of Markleeville and 24 mi southeast of Lake Tahoe.

 The mine site comprises approximately 250 acre of land surrounded by the Toiyabe National Forest, which is only accessible a few months a year.

 The approximately 22 million tons of sulfur ore-containing crushed rock at the mine are responsible for contaminating the Leviathan and Aspen Creek, which join
with Mountaineer Creek to form Bryant Creek which ultimately empties into the East Fork of the Carson River.

 These water bodies are listed as 303(d) impaired.

 The site location is seismically active.
</item 18>

<item 19>
Tabcorp Park Menangle
Tabcorp Park Menangle is a harness racing track in Sydney.

 Their main races are the Miracle Mile Pace, the NSW Derby, the NSW Oaks, the Len Smith Mile and the qualifiers for the Miracle Mile, the Allied Express Sprint
and the Canadian Club Sprint.

 It replaced Harold Park as Sydney's premier harness track in 2010.

 Fred Hastings and Anthony Manton are two callers that have called at the track before.
</item 19>

<item 20>
John Hatton (politician)
John Edward Hatton AO (born 29 May 1933) is former Australian politician, and a National Trust of Australia nominated Australian Living Treasure.

 He was the independent member of the Legislative Assembly of the New South Wales parliament for the seat of South Coast from 1973 to 1995.

 Notably, the allegations about police corruption Hatton raised in Parliament resulted in the Wood Royal Commission.

 He is currently a social activist in his local community.
</item 20>
=== END ITEM id=700162fd456b40aa ===
