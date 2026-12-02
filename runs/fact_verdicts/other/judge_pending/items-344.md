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

=== ITEM id=cb1b040b530a4429 ===
Gold sentences and facts:
Sentence 0:  The album includes collaborations with Popcaan, Zhu, Leikeli47, Dreezy, Flume and Pell.
  Fact 0.0: The album includes a collaboration with Popcaan.
  Fact 0.1: The album includes a collaboration with Zhu.
  Fact 0.2: The album includes a collaboration with Leikeli47.
  Fact 0.3: The album includes a collaboration with Dreezy.
  Fact 0.4: The album includes a collaboration with Flume.
  Fact 0.5: The album includes a collaboration with Pell.
Sentence 1: Steven Zhu (born 1989), known professionally as Zhu ( or ), is a Chinese American electronic musician and singer who has been active since the beginning of 2014, signed to Mind of a Genius Records and Columbia Records.
  Fact 1.0: Steven Zhu was born in 1989.
  Fact 1.1: Steven Zhu is known professionally as Zhu.
  Fact 1.2: Zhu is a Chinese American electronic musician.
  Fact 1.3: Zhu is a Chinese American singer.
  Fact 1.4: Zhu has been active since the beginning of 2014.
  Fact 1.5: Zhu is signed to Mind of a Genius Records.
  Fact 1.6: Zhu is signed to Columbia Records.

Retrieved items:
<item 1>
I Remember (AlunaGeorge album)
I Remember is the second studio album by English electronic music duo AlunaGeorge.

 It was released on 16 September 2016 by Island Records.

 The album includes collaborations with Popcaan, Zhu, Leikeli47, Dreezy, Flume and Pell.

 The album's lead single, "I'm in Control", was released in February 2016, featuring vocals from rapper Popcaan, and peaked at number 39 on the UK Singles
Chart.
</item 1>

<item 2>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 2>

<item 3>
King Electric
King Electric is Chris Isepp and Peter Hartwig.

 They took their first musical attempts at the end of 1980s / beginning 1990s and first met each other at the upcoming and flourishing Viennese techno scene
back in '92.

 While Hartwig was touring with the well known noise-pop band the Basket Boys, Isepp made first attentions as Electro DJ & Producer.
</item 3>

<item 4>
Method Man
Clifford Smith (born April 1, 1971), better known by his stage name Method Man, is an American rapper, record producer, and actor.

 He is known as a member of the East Coast hip hop collective Wu-Tang Clan.

 He is also one half of the hip hop duo Method Man & Redman.

 He took his stage name from the 1979 film "Method Man".

 In 1996, he won a Grammy Award for Best Rap Performance by a Duo or Group, for "I'll Be There for You/You're All I Need to Get By", with American R&B
singer-songwriter Mary J. Blige.
</item 4>

<item 5>
Oliver Lieb
Oliver Lieb (born 1969 in Frankfurt, Germany) is a German electronic music producer and DJ.

 Lieb is known to have more than a dozen aliases with over 200 productions and remixes in various electronic genres such as trance, house, and techno.

 He has also produced tracks for other artists.
</item 5>

<item 6>
The Cold Nose
The Cold Nose is the debut album by Department of Eagles.

 It has been reissued twice.

 It was originally released in the US as The Whitey On The Moon UK LP on Isota Records on October 21, 2003, and reissued in the UK as The Cold Nose on Melodic
Records on January 8, 2008.

 The American Dust October 7, 2008 US reissue contains four bonus tracks.

 The album is sample-heavy and multilayered.

 The second track, "Sailing By Night," contains a sample of the song "Meetings Along The Edge" from the Philip Glass and Ravi Shankar project "Passages", as
well as a sample from the Yellow Magic Orchestra track, Rydeen.

 The third track "Noam Chomsky Spring Break 2002" samples the Regina Spektor song "Prisoners".

 It also samples Astor Piazzolla's composition "Oblivion" in the opening and closing sequences.
</item 6>

<item 7>
Cherushii
Cherushii (Chelsea Faith Dolan) (September 14, 1983 – December 2, 2016) was an American electronic music producer, DJ, live performer, and radio host based in
San Francisco.

 Influenced by house music, Detroit techno, and disco, she released several recordings on the independent dance music label 100% Silk, including "Queen of
Cups", "Far Away So Close", and "Memory of Water", reissued in 2017.

 KQED named Cherushii's album "Meow Wolf’s Arcade Soundtracks: Wiggy’s Plasma Plex" one of the 10 best bay area albums of 2016.

 While Cherushii has received little recognition from mainstream media, her music is of enormous influence in the underground music scene.

 Fellow electronic musician Maria Minerva has called Cherushii criminally underrated.
</item 7>

<item 8>
Asian Kung-Fu Generation
Asian Kung-Fu Generation (アジアン・カンフー・ジェネレーション , Ajian Kanfū Jenerēshon , stylized as ASIAN KUNG-FU GENERATION) is a Japanese alternative rock band formed in
Yokohama, Japan, in 1996.

 For nearly its entire career, the band has consisted of vocalist Masafumi Gotō, guitarist Kensuke Kita, bassist Takahiro Yamada, and drummer Kiyoshi Ijichi.

 Starting out as a college band, Asian Kung-Fu Generation released a series of independent EPs featuring lyrics mostly sung in English.

 In 2002, they released their major-label EP debut "Hōkai Amplifier", from that point singing their lyrics in Japanese.

 The band's musical style is influenced by seminal Western alternative rock acts as well as their own local Japanese indie-rock and punk scene.

 Their songs incorporate various aspects of the genres, most typically expressing fast tempos and prominent power chord guitar riffs in addition to rhythmic
groove and emotional lyrics.
</item 8>

<item 9>
Can We Talk
The song has also been covered by a Japanese/Korean singer during June 2008.

 The song became the opening theme to the 2012 sitcom "1600 Penn".

 The song was sampled in hip hop duo Luniz's song "Playa Hata" from their debut album "Operation Stackola".

 The song was sung by 19-year-old Victor Sulfa during the semi-finals on season 3 of "New Zealand Idol" as well as Nikko Smith during the Top 10 round on season
4 of "American Idol".

 The song has been featured on at least two different compilation albums including Disc 14 of "Classic Soul Ballads" entitled "Tender Love" and Volume 6 of
MTV's "Party to Go" compilation albums series entitled "MTV Party to Go 6".
</item 9>

<item 10>
Super Star (S.H.E album)
Super Star is the fourth studio album by Taiwanese girl group S.H.E.

 It was released on 22 August 2003.

 Ella suffered a back injury during the shooting of a television show one month before the album was released.

 Because of this, Ella is absent from some of the music videos.

 As of 2006, the single "Super Star" from this album has been S.H.E's biggest hit.

 German producer Roberto "Geo" Rosan and vocalist Jade Villalon, as Sweetbox, composed "Super Star" for S.H.E during the sessions for Sweetbox's Adagio, and
they also released their own English version as a single at the time.

 In 2004, Canadian singer Skye Sweetnam re-recorded "Super Star" as "Superstar".
</item 10>

<item 11>
Sandy Rothman
Sandy Rothman (born January 30, 1946, Miami, Florida) is a San Francisco Bay Area bluegrass multi-instrumentalist and record producer.

 He plays mandolin, dobro and banjo, and he also sings.

 Rothman was a friend and colleague of Grateful Dead bandleader Jerry Garcia, and a member of the Jerry Garcia Acoustic Band.

 He played bluegrass with Garcia and David Nelson as the Black Mountain Boys in 1964, and has played with Bill Monroe and his Blue Grass Boys, Earl Taylor, Red
Allen, Jimmie Skinner, Larry Sparks, the Kentucky Colonels, Country Joe McDonald, Kathy Kallick and Clarence White, among other musicians.

 He has been described as "one of the chief biscuits when and where bluegrass music is discussed, scribed, or performed in northern California."
</item 11>

<item 12>
Monica Lynn
Monica Lynn is an American composer who lives and works in the San Francisco Bay area.

 She graduated with a Bachelor of Music degree from the University of Texas at Austin, where she studied with Stefan Kostka, David Neumeyer and Forrest Pierce.

 She continued her education at the University of Missouri in Kansas City where she studied with James Mobberley, Paul Rudy, Chen Yi, Zhou Long, and at the
University of California, Santa Cruz where she graduated with a Doctor of Musical Arts degree, studying with Ben Leeds Carson, David Cope, Karlton Hester, David
Evan Jones, Hi Kyung Kim, Paul Nauert and Peter Elsea.
</item 12>

<item 13>
Raleigh Moncrief
Raleigh Moncrief is an American electronic musician, record producer and recording engineer who has worked with Zach Hill, Dirty Projectors and !!!

.
</item 13>

<item 14>
Illmind
Ramon Ibanga, Jr., professionally known as Illmind (often stylized as !

llmind) is a Filipino American hip hop producer and educator from Bloomfield, New Jersey.

 He has co-written and produced hip-hop, pop, soul, and electronic music for labels such as Cash Money, Def Jam, and Aftermath, and has worked with artists such
as Andy Mineo, Kanye West, Drake, J. Cole, Dr. Dre, Ludacris, 50 Cent, Ariana Grande, and others.

 His accomplishments in 2016 include production on the new Hamilton Mixtape and Disney's Moana (2016 film), both created by Lin-Manuel Miranda.

 !

llmind has released several studio albums and had a number of songs and albums reach the music charts.

 His most recent album, "Human", is a collaboration with Joell Ortiz, and was released on July 17, 2015.

 Starting in 2008 !

llmind has released the free mixtape series "Blaps, Rhymes & Life," and he operates a producer showcase in New York city called Beats, Love, Alcohol & Party
(B.L.A.P.).
</item 14>

<item 15>
Kid Confucius
Kid Confucius were an eight-piece Australian band from Sydney, Australia.

 They formed in 2001 and have since played well over 400 live shows around the country, including major festivals as well as their own headline shows at venues
such as The Annandale Hotel and The Metro Theatre.

 In 2005 the band released a self-titled album and two singles "Words" and "Skintight."

 The album, a mish-mash of soul, hip-hop, pop and funk, received great critical acclaim, most notably from Rolling Stone who hailed the album as one of the
standout local releases of the year.

 "Words" also enjoyed some solid months of radio and TV play.

 The band released its second album Stripes in 2007 with three singles "Closer", "Last Straw" and "Moment".

 Stripes was the band's attempt at making a Detroit-era Motown soul album and it was quick to earn rave reviews from press around the country as well as a
publishing deal with Mushroom.

 "Moment" has enjoyed good radio play on triple j. Kid Confucius is set to release its third album in October 2008.

 The first single from this album, "Good Luck", is out now.
</item 15>

<item 16>
Vektroid
Ramona Andra Xavier (born August 19, 1992, known by her primary alias Vektroid) is an American electronic musician from Portland, Oregon.

 She has released music under her primary Vektroid alias, as well as others, such as dstnt, Laserdisc Visions, New Dreams Ltd., Macintosh Plus, Virtual
Information Desk, and PrismCorp Virtual Enterprises.

 Xavier played a prominent role in the popularization of the vaporwave subgenre with the release of her only studio album under her Macintosh Plus alias,
"Floral Shoppe", in 2011.

 The album helped popularize the vaporwave genre throughout the Internet.

 Since then, she has continued to release music through Bandcamp and other online platforms, and has recently collaborated with rapper Siddiq on two albums,
"Midnight Run" and "Palacio Del Rio" (both from 2016).
</item 16>

<item 17>
Candy Chen
Candy Chen (陳斯亞 born January 3, 1993) is a dancer, actress, host, singer, rapper and a model.

 She is featured on the Taiwanese variety shows: Blackie's Teenage Club and Blackie Lollipop.

 Candy was a member of the Taiwanese girl group Hey Girl from 2010 to 2011, and a member of from 2013 to 2016.

 She is 1/8th Dutch.

 She changed her name to Chen Yi-Ling in July 2012 to follow her mother's maiden name.

 Her English name becomes Nina Chen.

 In November 2013, she changed her name to Candy Chen (English Name) and Chen Si Ya (Chinese Name).
</item 17>

<item 18>
Greg Davis (musician)
Greg Davis is an American electronic musician who has recorded albums drawing from a wide variety of sources, including guitar, field recording, various
world/ethnic/traditional instruments, percussion, and voice, all processed through digital manipulation.

 After years of experience in hip-hop groups, jazz combos, free improvisation, and experimental composition, Davis moved toward computer-based music in 1997.

 At Depaul University in Chicago, he studied classical and jazz guitar alongside composition and jazz studies.

 In 1997, he started his own label, Autumn Records, to release his own music and the music of others.

 Davis moved to Boston in 1999 to pursue a master's degree in composition (which he received in June 2001) while independently immersing himself in the study of
electronic music.

 Since 2001, he has played shows all around the world and released records on a number of different labels.

 He has collaborated with Keith Fullerton Whitman, Ben Vida, Sebastien Roux, Chris Weisman, Steven Hess, Jeph Jerman, Akron/Family, Toby Aronson (as
Harmonizer), and Zach Wallace (as Sun Circle).
</item 18>

<item 19>
Zhu (musician)
Steven Zhu (born 1989), known professionally as Zhu ( or ), is a Chinese American electronic musician and singer who has been active since the beginning of
2014, signed to Mind of a Genius Records and Columbia Records.

 Until mid-2014, Zhu remained anonymous, asking to be judged by his music alone.

 His debut album, "Generationwhy", was released on 29 July 2016.
</item 19>

<item 20>
Ted Kooshian
Ted Kooshian (born October 8, 1961) is an American jazz pianist, keyboardist, and composer, who has performed with Aretha Franklin, Chuck Berry, Marvin
Hamlisch, Sarah Brightman, Il Divo, and Blood, Sweat, and Tears.

 Kooshian has played in many Broadway pit orchestras, and has been a member of the Ed Palermo Big Band since 1994.

 Originally from San Jose, California, Kooshian has been performing since the 1980s.
</item 20>
=== END ITEM id=cb1b040b530a4429 ===

=== ITEM id=d28855c445d56792 ===
Gold sentences and facts:
Sentence 0: All black military pilots who trained in the United States trained at Moton Field , the Tuskegee Army Air Field , and were educated at Tuskegee University , located near Tuskegee , Alabama . The group included five Haitians from the Haitian Air Force , and one pilot from Trinidad. . It also included a Hispanic or Latino airman born in the Dominican Republic .
  Fact 0.0: All black military pilots who trained in the United States trained at Moton Field.
  Fact 0.1: All black military pilots who trained in the United States trained at the Tuskegee Army Air Field.
  Fact 0.2: All black military pilots who trained in the United States were educated at Tuskegee University.
  Fact 0.3: Tuskegee University is located near Tuskegee, Alabama.
  Fact 0.4: The group included five Haitians from the Haitian Air Force.
  Fact 0.5: The group included one pilot from Trinidad.
  Fact 0.6: The group included a Hispanic or Latino airman born in the Dominican Republic.

Retrieved items:
<item 1>
Tuskegee Airmen
Finally , on 3 April 1939 , Appropriations Bill Public Law 18 was passed by Congress containing an amendment by Senator Harry H. Schwartz , designating funds
for training African - American pilots . The War Department managed to put the money into funds of civilian flight schools willing to train black Americans .
War Department tradition and policy mandated the segregation of African - Americans into separate military units staffed by white officers , as had been done
previously with the 9th Cavalry , 10th Cavalry , 24th Infantry Regiment and 25th Infantry Regiment . When the appropriation of funds for aviation training
created opportunities for pilot cadets , their numbers diminished the rosters of these older units . In 1941 , the War Department and the Army Air Corps , under
pressure -- three months before its transformation into the USAAF -- constituted the first all - black flying unit , the 99th Pursuit Squadron . Due to the
restrictive nature of selection policies , the situation did not seem promising for African - Americans since , in 1940 , the U.S. Census Bureau reported there
were only 124 African - American pilots in the nation .
</item 1>

<item 2>
Tuskegee Airmen
The 477th Bombardment Group was formed in 1944 to extend the so - called `` Tuskegee experiment '' by allowing black aviators to serve on bomber crews . The aim
was to send pilots -- many of them veterans of the original Tuskegee fighter group -- back to the States for training on B - 25 bombers . While in Indiana ,
some of the African - American officers were arrested and charged with mutiny after entering an all - white officers ' club . Marshall , then a young lawyer ,
represented the 100 black officers who had landed in jail as a result of the confrontation . The men were soon released ( although one was later convicted of
violent conduct and fined ) . Other members of the Tuskegee Airmen have made contributions in the world of business . Eugene Winslow founded Afro - Am
Publishing in Chicago , Illinois , which published Great Negroes Past and Present in 1963 . Daniel `` Chappie '' James Jr. started his career in the early 1940s
at Tuskegee , joining the Army Air Corps in July 1943 .
</item 2>

<item 3>
Tuskegee Airmen
Some ground crews trained at Mather before rotating to Inglewood . Gunners learned to shoot at Eglin Field , Florida . Bombers - navigators learned their trades
at Hondo Army Air Field and Midland Air Field , Texas or at Roswell , New Mexico . Training of the new African - American crewmen also took place at Sioux Falls
, South Dakota , Lincoln , Nebraska , and Scott Field , Belleville , Illinois . Once trained , the air and ground crews would be spliced into a working unit at
Selfridge . Command difficulties ( edit ) The new group 's first commanding officer was Colonel Robert Selway , who had also commanded the 332nd Fighter Group
before it deployed for combat overseas . Like his ranking officer , Major General Frank O'Driscoll Hunter from Georgia , Selway was a racial segregationist .
Hunter was blunt about it , saying such things as , `` ... racial friction will occur if colored and white pilots are trained together . '' He backed Selway 's
violations of Army Regulation 210 - 10 , which forbade segregation of air base facilities .
</item 3>

<item 4>
Graph query row:
entity: 99th Pursuit Squadron
relationship: LOCATED_IN
connected_to: Tuskegee University
located_in: Tuskegee University
</item 4>

<item 5>
Tuskegee Airmen
African - American contractor McKissack and McKissack , Inc. was in charge of the contract . The company 's 2,000 workmen , the Alabama Works Progress
Administration , and the U.S. Army built the airfield in only six months . The construction was budgeted at $1,663,057 . The airmen were placed under the
command of Captain Benjamin O. Davis , Jr. , one of only two black line officers then serving . During training , Tuskegee Army Air Field was commanded first by
Major James Ellison . Ellison made great progress in organizing the construction of the facilities needed for the military program at Tuskegee . However , he
was transferred on 12 January 1942 , reputedly because of his insistence that his African - American sentries and Military Police had police authority over
local Caucasian civilians . His successor , Colonel Frederick von Kimble , then oversaw operations at the Tuskegee airfield . Contrary to new Army regulations ,
Kimble maintained segregation on the field in deference to local customs in the state of Alabama , a policy that was resented by the airmen .
</item 5>

<item 6>
Tuskegee Airmen
Military Red Ball Express Strategic bombing during World War II Port Chicago disaster Walterboro Army Airfield training site and memorial Willa Brown Notes (
edit ) Jump up ^ U.S. state and local laws enacted between 1876 and 1965 that mandated de jure racial segregation in all public activities were collectively
known as the `` Jim Crow laws '' ; the name derivation from a contemporary pejorative for Black Americans . Jump up ^ `` Pursuit '' being the U.S. term for ``
fighter '' to May 1942 . Jump up ^ It may have been a lawsuit from a rejected candidate , that caused the USAAC to accept black applicants . Yancey Williams ,
an African American otherwise qualified for military pilot 's training , filed suit in the District Court in Washington , DC for admittance to training . He was
backed by the National Association of for the Advancement of Colored People . Jump up ^ The Coffey School of Aeronautics in Chicago was also considered .
Tuskegee 's already existent CPTP , ground school training facilities , availability of nearby Montgomery Field , and better flying weather certainly offered
some advantages .
</item 6>

<item 7>
Tuskegee Airmen
Census Bureau reported there were only 124 African - American pilots in the nation . The exclusionary policies failed dramatically when the Air Corps received
an abundance of applications from men who qualified , even under the restrictive requirements . Many of the applicants already had participated in the Civilian
Pilot Training Program , unveiled in late December 1938 ( CPTP ) . Tuskegee University had participated since 1939 . Testing ( edit ) This section does not cite
any sources . Please help improve this section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2017 ) (
Learn how and when to remove this template message ) The U.S. Army Air Corps had established the Psychological Research Unit 1 at Maxwell Army Air Field ,
Montgomery , Alabama , and other units around the country for aviation cadet training , which included the identification , selection , education , and training
of pilots , navigators , and bombardiers .
</item 7>

<item 8>
Tuskegee Airmen
Several of the Tuskegee Airmen had logged over 900 flight hours by this time . Nevertheless , by Colonel Selway 's fiat , they were trainees . Off - base was no
better ; many businesses in Seymour would not serve African - Americans . A local laundry would not wash their clothes , yet willingly laundered those of
captured German soldiers . In early April 1945 , the 118th Base Unit transferred in from Godman Field ; its African - American personnel held orders that
specified they were base cadre , not trainees . On 5 April , officers of the 477th peaceably tried to enter the whites - only Officer 's Club . Selway had been
tipped off by a phone call , and had the assistant provost marshal and base billeting manager stationed at the door to refuse the 477th officers entry . The
latter , a major , ordered them to leave , and took their names as a means of arresting them when they refused . It was the beginning of the Freeman Field
Mutiny .
</item 8>

<item 9>
Tuskegee Airmen
After landing , she cheerfully announced , `` Well , you can fly all right . '' The subsequent brouhaha over the First Lady 's flight had such an impact it is
often mistakenly cited as the start of the CPTP at Tuskegee , even though the program was already five months old . Eleanor Roosevelt used her position as a
trustee of the Julius Rosenwald Fund to arrange a loan of $175,000 to help finance the building of Moton Field . Formation ( edit ) Major James A. Ellison
returns the salute of Mac Ross , as he reviews the first class of Tuskegee cadets ; flight line at U.S. Army Air Corps basic and advanced flying school , with
Vultee BT - 13 trainers in the background , Tuskegee , Alabama , 1941 On 11 September 1941 , the 99th Pursuit Squadron was activated at Chanute Field in Rantoul
, Illinois . A cadre of 271 enlisted men was trained in aircraft ground support trades at Chanute , beginning in July 1941 ; the skills being taught were so
technical that setting up segregated classes was deemed impossible .
</item 9>

<item 10>
Tuskegee Airmen
Later that year , the Air Corps replaced Kimble . His replacement had been the director of instruction at Tuskegee Army Airfield , Major Noel F. Parrish .
Counter to the prevalent racism of the day , Parrish was fair and open - minded and petitioned Washington to allow the Tuskegee Airmen to serve in combat .
Instrument certificate for Tuskegee Airman Robert M. Glass , signed by Parrish The strict racial segregation the U.S. Army required gave way in the face of the
requirements for complex training in technical vocations . Typical of the process was the development of separate African - American flight surgeons to support
the operations and training of the Tuskegee Airmen . Before the development of this unit , no U.S. Army flight surgeons had been black . Training of African -
American men as aviation medical examiners was conducted through correspondence courses until 1943 , when two black physicians were admitted to the U.S. Army
School of Aviation Medicine at Randolph Field , Texas . This was one of the earliest racially integrated courses in the U.S. Army .
</item 10>

<item 11>
Tuskegee Airmen
This small number of enlisted men became the core of other black squadrons forming at Tuskegee and Maxwell Fields in Alabama . The Tuskegee program officially
began June 1941 with the 99th Pursuit Squadron at Tuskegee University . The unit consisted of 47 officers and 429 enlisted men , and was backed by an entire
service arm . After primary training at Moton Field , they were moved to the nearby Tuskegee Army Air Field , about 10 miles ( 16 km ) to the west for
conversion training onto operational types . Consequently , Tuskegee Army Air Field became the only Army installation performing three phases of pilot training
( basic , advanced , and transition ) at a single location . Initial planning called for 500 personnel in residence at a time . By mid-1942 , over six times
that many were stationed at Tuskegee , even though only two squadrons were training there . War poster featuring a Tuskegee Airman Tuskegee Army Airfield was
similar to already - existing airfields reserved for training white pilots , such as Maxwell Field , only 40 miles ( 64 km ) distant .
</item 11>

<item 12>
Tuskegee Airmen
This was one of the earliest racially integrated courses in the U.S. Army . Seventeen flight surgeons served with the Tuskegee Airmen from 1941 - 49 . At that
time , the typical tour of duty for a U.S. Army flight surgeon was four years . Six of these physicians lived under field conditions during operations in North
Africa , Sicily , and Italy . The chief flight surgeon to the Tuskegee Airmen was Dr. Vance H. Marchbanks , Jr. , MD , a childhood friend of Benjamin Davis .
The accumulation of washed - out cadets at Tuskegee and the propensity of other commands to `` dump '' African - American personnel on the post exacerbated the
difficulties of administering Tuskegee . A shortage of jobs for them made these enlisted men a drag on Tuskegee 's housing and culinary departments . Trained
officers were also left idle , as the plan to shift African - American officers into command slots stalled , and white officers not only continued to hold
command , but were joined by additional white officers assigned to the post .
</item 12>

<item 13>
Tuskegee Airmen
Their missions took them over Italy and enemy occupied parts of central and southern Europe . Their operational aircraft were , in succession : Curtiss P - 40
Warhawk , Bell P - 39 Airacobra , Republic P - 47 Thunderbolt and North American P - 51 Mustang fighter aircraft . Tuskegee Airmen bomber units ( edit )
Formation ( edit ) With African - American fighter pilots being trained successfully , the Army Air Force now came under political pressure from the NAACP and
other civil rights organizations to organize a bomber unit . There could be no defensible argument that the quota of 100 African - American pilots in training
at one time , or 200 per year out of a total of 60,000 American aviation cadets in annual training , represented the service potential of 13 million African -
Americans . On 13 May 1943 , the 616th Bombardment Squadron was established as the initial subordinate squadron of the 477th Bombardment Group . The squadron
was activated on 1 July 1943 , only to be inactivated on 15 August 1943 .
</item 13>

<item 14>
Tuskegee Airmen
They formed the 332nd Fighter Group and the 477th Bombardment Group of the United States Army Air Forces . The name also applies to the navigators , bombardiers
, mechanics , instructors , crew chiefs , nurses , cooks and other support personnel . All black military pilots who trained in the United States trained at
Moton Field , the Tuskegee Army Air Field , and were educated at Tuskegee University , located near Tuskegee , Alabama . The group included five Haitians from
the Haitian Air Force , and one pilot from Trinidad. . It also included a Hispanic or Latino airman born in the Dominican Republic . Although the 477th
Bombardment Group trained with North American B - 25 Mitchell bombers , they never served in combat . The 99th Pursuit Squadron ( later , 99th Fighter Squadron
) was the first black flying squadron , and the first to deploy overseas ( to North Africa in April 1943 , and later to Sicily and Italy ) . The 332nd Fighter
Group , which originally included the 100th , 301st , and 302nd Fighter Squadrons , was the first black flying group .
</item 14>

<item 15>
Tuskegee Airmen
The white population of Freeman Field was 250 officers and 600 enlisted men . Superimposed on it were 400 African - American officers and 2,500 enlisted men of
the 477th and its associated units . Freeman Field had a firing range , usable runways , and other amenities useful for training . African - American airmen
would work in proximity with white ones ; both would live in a public housing project adjacent to the base . Colonel Selway turned the non-commissioned officers
out of their club and turned it into a second officers club . He then classified all white personnel as cadre , and all African - Americans as trainees . One
officers club became the cadre 's club . The old Non-Commissioned Officers Club , promptly sarcastically dubbed `` Uncle Tom 's Cabin '' , became the trainee 's
officers club . At least four of the trainees had flown combat in Europe as fighter pilots , and had about four years in service . Four others had completed
training as pilots , bombardiers and navigators , and may have been the only triply qualified officers in the entire Air Corps .
</item 15>

<item 16>
Tuskegee Airmen
Psychologists employed in these research studies and training programs used some of the first standardized tests to quantify IQ , dexterity and leadership
qualities to select and train the best - suited personnel for the roles of bombardier , navigator , and pilot . The Air Corps determined that the existing
programs would be used for all units , including all - black units . At Tuskegee , this effort continued with the selection and training of the Tuskegee Airmen
. The War Department set up a system to accept only those with a level of flight experience or higher education which ensured that only the most able and
intelligent African - American applicants were able to join . The first Lady 's flight ( edit ) The budding flight program at Tuskegee received a publicity
boost when First Lady Eleanor Roosevelt inspected it in March 1941 , and flew with African - American chief civilian instructor C. Alfred `` Chief '' Anderson .
Anderson , who had been flying since 1929 , and was responsible for training thousands of rookie pilots , took his prestigious passenger on a half - hour flight
in a Piper J - 3 Cub . After landing , she cheerfully announced , `` Well , you can fly all right . ''
</item 16>

<item 17>
Tuskegee Airmen
One rationale behind the non-assignment of trained African - American officers was stated by the commanding officer of the Army Air Forces , General Henry ``
Hap '' Arnold : `` Negro pilots can not be used in our present Air Corps units since this would result in Negro officers serving over white enlisted men
creating an impossible social situation . '' Combat assignment ( edit ) Eight Tuskegee Airmen in front of a P - 40 fighter aircraft The 99th was finally
considered ready for combat duty by April 1943 . It shipped out of Tuskegee on 2 April , bound for North Africa , where it would join the 33rd Fighter Group and
its commander , Colonel William W. Momyer . Given little guidance from battle - experienced pilots , the 99th 's first combat mission was to attack the small
strategic volcanic island of Pantelleria in the Mediterranean Sea to clear the sea lanes for the Allied invasion of Sicily in July 1943 . The air assault on the
island began 30 May 1943 . The 99th flew its first combat mission on 2 June .
</item 17>

<item 18>
Tuskegee Airmen
Harry Stewart , James Harvey III and Herbert Alexander . Lt. Harvey said , `` We had a perfect score . Three missions , two bombs per plane . We did n't guess
at anything , we were good . '' They received congratulations from the Governor of Ohio , and Air Force commanders across the nation . After segregation in the
military was ended in 1948 by President Harry S. Truman with Executive Order 9981 , the veteran Tuskegee Airmen now found themselves in high demand throughout
the newly formed United States Air Force . Some taught in civilian flight schools , such as the black - owned Columbia Air Center in Maryland . On 11 May 1949 ,
Air Force Letter 35.3 was published , which mandated that black Airmen be screened for reassignment to formerly all - white units according to qualifications .
Tuskegee Airmen were instrumental in postwar developments in aviation . Edward A. Gibbs was a civilian flight instructor in the U.S. Aviation Cadet Program at
Tuskegee during its inception . He later became the founder of Negro Airmen International , an association joined by many airmen .
</item 18>

<item 19>
Tuskegee Airmen
) . Another one of the Airmen ( Craig Robinson ) says to Amelia Earhart ( Amy Adams ) , `` A lot of people did n't think we could fly , either ... thanks for
clearing the runway for us . '' Black Angels Over Tuskegee ( 2015 ) , an Off - Broadway play about the Airmen written and directed by Layon Gray , currently
performs in New York City . Squadron images ( edit ) Patch of the 99th Fighter Squadron Patch of the 100th Fighter Squadron Patch of the 301st Fighter Squadron
Patch of the 302d Fighter Squadron See also ( edit ) United States Air Force portal 92nd Infantry Division 93rd Infantry Division 555th Parachute Infantry
Battalion `` Triple Nicklel '' 761st Tank Battalion Bessie Coleman -- first African - American civil aviator Fly ( 2009 play about the Tuskegee Airmen ) List of
African - American Medal of Honor recipients Military history of African - Americans Racial discrimination against African - Americans in the U.S.
</item 19>

<item 20>
Tuskegee Airmen
By September 1943 , the number of washed - out cadets on base had surged to 286 , with few of them working . In January 1944 , the 477th Bombardment Group was
reactivated . At the time , the usual training cycle for a bombardment group took three to four months . The 477th would eventually contain four medium bomber
squadrons . Slated to comprise 1,200 officers and enlisted men , the unit would operate 60 North American B - 25 Mitchell bombers . The 477th would go on to
encompass three more bomber squadrons -- the 617th Bombardment Squadron , the 618th Bombardment Squadron , and the 619th Bombardment Squadron . The 477th was
anticipated to be ready for action in November 1944 . The home field for the 477th was Selfridge Field , located outside Detroit , however , other bases would
be used for various types of training courses . Twin - engine pilot training began at Tuskegee while transition to multi-engine pilot training was at Mather
Field , California . Some ground crews trained at Mather before rotating to Inglewood .
</item 20>
=== END ITEM id=d28855c445d56792 ===

=== ITEM id=cd1851883005545a ===
Gold sentences and facts:
Sentence 0: Ravi Sethi (born 1947) is an Indian computer scientist retired from Bell Labs and president of Avaya Labs Research.
  Fact 0.0: Ravi Sethi was born in 1947.
  Fact 0.1: Ravi Sethi is an Indian computer scientist.
  Fact 0.2: Ravi Sethi retired from Bell Labs.
  Fact 0.3: Ravi Sethi is president of Avaya Labs Research.
Sentence 1: Nokia Bell Labs (formerly named AT&T Bell Laboratories, Bell Telephone Laboratories and Bell Labs) is an American research and scientific development company, owned by Finnish company Nokia.
  Fact 1.0: Nokia Bell Labs was formerly named AT&T Bell Laboratories.
  Fact 1.1: Nokia Bell Labs was formerly named Bell Telephone Laboratories.
  Fact 1.2: Nokia Bell Labs was formerly named Bell Labs.
  Fact 1.3: Nokia Bell Labs is an American research and scientific development company.
  Fact 1.4: Nokia Bell Labs is owned by the Finnish company Nokia.
Sentence 2:  Its headquarters are located in Murray Hill, New Jersey, in addition to other laboratories around the rest of the United States and in other countries.
  Fact 2.0: The headquarters of Nokia Bell Labs are located in Murray Hill, New Jersey.
  Fact 2.1: Nokia Bell Labs has other laboratories around the rest of the United States.
  Fact 2.2: Nokia Bell Labs has laboratories in other countries.

Retrieved items:
<item 1>
Pharma Medica
Pharma Medica Research Inc. is an American research and development company that works with pharmaceutical companies and performs clinical trials in the
pharmaceutical and biotechnology industry.

 The company is based in Toronto, Canada with headquarters in Mississauga, Ontario.

 Pharma Medica has locations in Scarborough, Ontario and St. Charles, Missouri.
</item 1>

<item 2>
Genpact
Genpact is a global business process management and services and IT corporation with key offices in New York City, United States.

 It’s listed on the New York Stock Exchange under the symbol G.In 2016, the company reported net revenues of US$2.57 billion with more than 77,000 employees in
20 countries.

 Genpact provides consulting services to hundreds of clients, including approximately one-fifth of the Fortune Global 500.
</item 2>

<item 3>
Sethi–Ullman algorithm
In computer science, the Sethi–Ullman algorithm is an algorithm named after Ravi Sethi and Jeffrey D. Ullman, its inventors, for translating abstract syntax
trees into machine code that uses as few registers as possible.
</item 3>

<item 4>
Suresh Kashinath Haware
Suresh Haware or Suresh Kashinath Haware is a member of the Bharatiya Janata Party (BJP) from the Belapur constituency.

 He was a nuclear scientist till he became a politician.

 Suresh Haware is also the managing director of Haware Engineers & Builders Pvt. Ltd. and he has always dreamt of building good homes for the residents of Navi
Mumbai.

 Suresh Haware and the company Haware Engineers & Builders Pvt. Ltd. have been credit to be the pioneers of "affordable housing" in India.

 Having won many prestigious awards like Glory of India award from Institute of Economic Studies (IES) and Artists in Concrete Award, Haware Builders is one of
the most trusted names in the real estate market in Mumbai, Navi Mumbai & Thane, with their latest project being Haware Citi at Ghodbunder Road in Thane.

 Suresh Haware has stood in the 2009 elections from Belapur constituency.
</item 4>

<item 5>
Mark Krikorian
Mark Krikorian has been the executive director of the Center for Immigration Studies, a think-tank in Washington, D. C., since 1995.

 The Center describes itself as an "independent, non-partisan research organization" in Washington, D. C., that examines and critiques the impact of immigration
on the United States.

 Animated by a "pro-immigrant, low-immigration vision which seeks fewer immigrants, but a warmer welcome for those admitted", the Center was established in 1985
to provide immigration research.

 Krikorian is a regular contributor to the conservative publication "National Review", and is a regular participant at "National Review Online's" "The Corner."
</item 5>

<item 6>
Rochelle Buffenstein
Rochelle (Shelley) Buffenstein is a staff scientist at Calico, an Alphabet, Inc. funded research outfit investigating aging.

 Previously, she had been a professor of Physiology at theBarshop Institute for Longevity and Aging Studies at the University of Texas Health Science Center at
San Antonio.

 Her research focuses on comparative vertebrate physiology, energetics, cancer biology, and aging.

 She has worked with marsupials, mole-rats, tenrecs, bats, subterranean mammals, and primates.

 Her best known work involves exceptional aging -- specifically, why naked mole-rats live for so much longer than other rodents.

 Her lab has investigated theories of aging including oxidative damage theory, the advanced glycation end product theory, and the telomere theory.
</item 6>

<item 7>
Ravi Sethi
Ravi Sethi (born 1947) is an Indian computer scientist retired from Bell Labs and president of Avaya Labs Research.

 He also serves as a member of the National Science Foundation's Computer and Information Science and Engineering (CISE) Advisory Committee.

 He is best known as one of three authors of the classic computer science textbook "", also known as the "Dragon Book".
</item 7>

<item 8>
Profiles span companies, organizations, people, and technologies: Pharma Medica conducts pharmaceutical trials in Ontario and Missouri; Genpact is a global
BPM/IT firm, formerly led by Pramod Bhasin; Summit BHC operates U.S. addiction-treatment centers. Triple Canopy merged with Academi in 2014 to form Constellis.
Other subjects include geothermal binary-cycle power, FuelCell Energy, packaging maker Krones, Polish firms, media and investment groups, retailers,
</item 8>

<item 9>
David H. Bailey
David Harold Bailey (born 1948) is a mathematician and computer scientist.

 He received his B.S. in mathematics from Brigham Young University in 1972 and his Ph.D. in mathematics from Stanford University in 1976.

 He worked for 14 years as a computer scientist at NASA Ames Research Center, but since 1998 has been at the Lawrence Berkeley National Laboratory.

 He is now officially retired, but continues as an active researcher.

 He is also a Research Associate at the University of California, Davis, Department of Computer Science.
</item 9>

<item 10>
The profiles span medicine, science, technology, education, and philanthropy. James P. Comer’s school-development program has reached over 600 schools; Pamela
Davis leads Case Western Reserve’s medical school. Ravi Sethi co-authored the “Dragon Book,” while David Bailey researches mathematics and computing. Other
notable figures include Nobel laureate Peter Doherty; former acting U.S. Surgeon General Steven Galson; engineer Edward Keonjian, an early microelectronics
pioneer; and researchers in
</item 10>

<item 11>
Kenneth Hess
Kenneth Lafferty Hess (born January 22, 1953) is an engineer, author, entrepreneur, and philanthropist.

 Hess is founder and president of Science Buddies, a non-profit organization dedicated to furthering science literacy through the creation of free resources and
services for K-12 students, teachers, and families.

 He holds one of the first software patents ever granted and has designed and/or developed dozens of commercial software, content, and Internet products,
including Family Tree Maker, one of the all-time best-selling home software programs.

 Among his awards are a "PC Magazine" Editor's Choice, "PC Magazine" Top 100 Web Site, a Software Publishing Association Codie, and a "Science" Prize for Online
Resources in Education (SPORE).
</item 11>

<item 12>
Umesh Varshney
Umesh Varshney (born 1957) is an Indian molecular biologist, academician and the head of the "Prof.Umesh Varshney's Lab" at the Indian Institute of Science,
Bengaluru.

 He is a J. C. Bose National Fellow of the Department of Science and Technology and is known for his studies on protein synthesis and DNA repair in "Escherichia
coli" and Mycobacterium tuberculosis.

 An elected fellow of the Indian Academy of Sciences, Indian National Science Academy and the National Academy of Sciences (India), he is also a recipient of
the National Bioscience Award for Career Development of the Government of India.

 The Council of Scientific and Industrial Research, the apex agency of the Government of India for scientific research, awarded him the Shanti Swarup Bhatnagar
Prize for Science and Technology, one of the highest Indian science awards, in 2001, and then in 2014 with the G. N. Ramachandran Gold Medal for Excellence in
Biological Sciences & Technology for his contributions to biological sciences.
</item 12>

<item 13>
Richard Yoo
Richard Yoo is an American entrepreneur, the co-founder and former CEO of the web hosting company Rackspace, and the founder and former CEO of web hosting
company ServerBeach.
</item 13>

<item 14>
Center for Climate Systems Research (CCSR)
The Center for Climate Systems Research is a key Earth Institute center with over 25 scientists and staff researching issues involving the interplay between
Earth's climate and society.

 The center's motto is "Columbia's Gateway to NASA and Beyond", as it has a special relationship with the NASA Goddard Institute for Space Studies (GISS).

 It is a "Gateway to NASA", because the center is co-located with GISS in Columbia University's Armstrong Hall above Tom's Restaurant in New York City.

 In this historic location, Columbia and NASA scientists work together closely to understand the Earth's climate and how changes can impact society both in the
United States and around the world.

 Importantly, CCSR scientists also work with many other partners – governmental, private sector, and non-governmental organizations – to answer these
challenging scientific and socioeconomic questions (i.e., "and Beyond").

 The director of CCSR is Dr. Michael J. Puma.
</item 14>

<item 15>
Take-Two Interactive
Take-Two Interactive Software, Inc. is an American multinational publisher and distributor of video games and video game peripherals. Take-Two wholly owns
publishers Rockstar Games and 2K Games.

 The company's headquarters are in New York City, with international headquarters in Windsor, United Kingdom.

 Development studio locations include San Diego, Vancouver, Toronto and Novato, California.

 Notable game series published by Take-Two include "Grand Theft Auto", "Civilization", "NBA 2K", "BioShock" and "Borderlands".

 As owner of 2K Games, Take-Two publishes its 2K Sports titles, and creates free-to-play mobile titles through Social Point.

 It also acted as the publisher of Bethesda Softworks's 2006 game, "".

 As of September 2017, it is the third largest publicly-traded game company (after Activision Blizzard and Electronic Arts) in the Americas and Europe.
</item 15>

<item 16>
Clickworkers
ClickWorkers is a small NASA experimental project that uses public volunteers (nicknamed "clickworkers" on the site) for scientific tasks.

 Clickworkers are able to work when, and for however long they choose, doing routine analysis that would normally require months of work by scientists or
graduate students.

 The web site and database were created and maintained by one engineer, Bob Kanefsky, and advised by two scientists, Nadine Barlow and Virginia Gulick.

 The pilot study was sponsored by the NASA Ames Director's Discretionary Fund.
</item 16>

<item 17>
Von Braun Center for Science &amp; Innovation
The Von Braun Center for Science & Innovation (VCSI ) is a non-profit research and development organization based in Huntsville, Alabama and is named for
pioneering aerospace engineer Wernher von Braun.

 VCSI is affiliated with NASA, Department of Defense and other federal government agencies.
</item 17>

<item 18>
Bell Labs
Nokia Bell Labs (formerly named AT&T Bell Laboratories, Bell Telephone Laboratories and Bell Labs) is an American research and scientific development company,
owned by Finnish company Nokia.

 Its headquarters are located in Murray Hill, New Jersey, in addition to other laboratories around the rest of the United States and in other countries.
</item 18>

<item 19>
Franz Josef Och
Franz Josef Och (November 2, 1971) is a German computer scientist.

 He is currently working at Grail (an Illumina company) as Head of Data Science.

 Prior to this he was Chief Data Scientist at Human Longevity Inc., and earlier worked for Google as a Distinguished Research Scientist and head of machine
translation based at Google's Mountain View, California, headquarters south of San Francisco.
</item 19>

<item 20>
Joshua Bloom
Joshua Simon Bloom (born June 8, 1974 in Washington, D.C.) is an American astrophysicist, full professor of astronomy at the University of California, Berkeley,
and was the CTO and co-founder of the machine-learning company wise.io (acquired by General Electric, 2016).

 He received a Bachelor of Arts in astronomy and astrophysics and physics from the Harvard College in 1996, an M.Phil from Cambridge University in 1997, and a
PhD in astronomy from the California Institute of Technology in 2002.

 He was a Junior Fellow of the Harvard Society of Fellows from 2002 to 2005.

 His astronomy research focuses on gamma-ray bursts and other astrophysical transients such as supernovae and tidal disruption events.

 He is author of the book "What Are Gamma-Ray Bursts?"

 published by Princeton University Press in 2011.
</item 20>
=== END ITEM id=cd1851883005545a ===

=== ITEM id=f4f7a49c3c73a673 ===
Gold sentences and facts:
Sentence 0: Francis Keogh Gleason (April 14, 1906 – December 18, 1982) was a resident set decorator at MGM studios for over 40 years.
  Fact 0.0: Francis Keogh Gleason was born on April 14, 1906.
  Fact 0.1: Francis Keogh Gleason died on December 18, 1982.
  Fact 0.2: Francis Keogh Gleason was a resident set decorator at MGM studios.
  Fact 0.3: Francis Keogh Gleason was a resident set decorator at MGM studios for over 40 years.
Sentence 1:  In that time he won 4 Academy Awards (for "An American in Paris" in 1951, "The Bad and the Beautiful" in 1952, "Somebody Up There Likes Me" in 1956 and "Gigi" in 1958) and was nominated an additional 3 times.
  Fact 1.0: Francis Keogh Gleason won 4 Academy Awards during his time at MGM.
  Fact 1.1: Francis Keogh Gleason won an Academy Award for 'An American in Paris' in 1951.
  Fact 1.2: Francis Keogh Gleason won an Academy Award for 'The Bad and the Beautiful' in 1952.
  Fact 1.3: Francis Keogh Gleason won an Academy Award for 'Somebody Up There Likes Me' in 1956.
  Fact 1.4: Francis Keogh Gleason won an Academy Award for 'Gigi' in 1958.
  Fact 1.5: Francis Keogh Gleason was nominated for an Academy Award an additional 3 times.
Sentence 2: Somebody Up There Likes Me is a 1956 American drama film based on the life of middleweight boxing legend Rocky Graziano.
  Fact 2.0: Somebody Up There Likes Me is a 1956 American drama film.
  Fact 2.1: Somebody Up There Likes Me is based on the life of middleweight boxing legend Rocky Graziano.

Retrieved items:
<item 1>
List of accolades received by True Grit
"True Grit" is a 2010 American Western film directed by the Coen brothers.

 It is the second adaptation of Charles Portis' 1968 novel of the same name, which was previously released in 1969 featuring John Wayne.

 The 2010 version stars Jeff Bridges, Hailee Steinfeld and Matt Damon.

 It was released by Paramount Pictures in the United States and Canada on December 22, 2010, grossing over USD $25.6 million at the box office, twice its
pre-release projections, in its opening weekend.

 Since then it has made over USD $171 million domestically and USD $249 million worldwide.

 The film was well received by movie critics, with an approval rating of 96 percent on the review aggregator Rotten Tomatoes.

 It has appeared in more than a dozen movie reviewers' Top Ten lists for the best movies of the year.
</item 1>

<item 2>
Academy Award for Best Film Editing
The Academy Award for Best Film Editing is one of the annual awards of the Academy of Motion Picture Arts and Sciences (AMPAS).

 Nominations for this award are closely correlated with the Academy Award for Best Picture.

 For 33 consecutive years, 1981 to 2013, every Best Picture winner had also been nominated for the Film Editing Oscar, and about two thirds of the Best Picture
winners have also won for Film Editing.

 Only the principal, "above the line" editor(s) as listed in the film's credits are named on the award; additional editors, supervising editors, etc. are not
currently eligible.

 The nominations for this Academy Award are determined by a ballot of the voting members of the Editing Branch of the Academy; there were 220 members of the
Editing Branch in 2012.

 The members may vote for up to five of the eligible films in the order of their preference; the five films with the largest vote totals are selected as
nominees.

 The Academy Award itself is selected from the nominated films by a subsequent ballot of all active and life members of the Academy.
</item 2>

<item 3>
Steve McQueen (director)
Steven Rodney "Steve" McQueen (born 9 October 1969) is an English film director, producer, screenwriter, and video artist.

 For his 2013 film, "12 Years a Slave", a historical drama adaptation of an 1853 slave narrative memoir, he won an Academy Award, BAFTA Award for Best Film, and
Golden Globe Award for Best Motion Picture – Drama, as a producer, and he also received the award for Best Director from the New York Film Critics Circle.

 McQueen is the first black filmmaker to win an Academy Award for Best Picture.

 McQueen is known for his collaborations with actor Michael Fassbender, who has starred in all three of McQueen's feature films as of 2014.

 McQueen's other feature films are "Hunger" (2008), a historical drama about the 1981 Irish hunger strike, and "Shame" (2011), a drama about an executive
struggling with sex addiction.
</item 3>

<item 4>
Leonard Schrader
Leonard Schrader (November 30, 1943 – November 2, 2006) was an American screenwriter and director, most notable for his ability to write Japanese language films
and for his many collaborations with his brother, Paul Schrader.

 He earned an Academy Award Nomination for the screenplay he wrote for the film "Kiss of the Spider Woman".
</item 4>

<item 5>
The Man with the Golden Arm
The Man with the Golden Arm is a 1955 American drama film with elements of film noir, based on the novel of the same name by Nelson Algren, which tells the
story of a drug addict who gets clean while in prison, but struggles to stay that way in the outside world.

 Although the addictive drug is never identified in the film, according to the American Film Institute "most contemporary and modern sources assume that it is
heroin", in contrast to Algren's book which named the drug as morphine.

 The film stars Frank Sinatra, Eleanor Parker, Kim Novak, Arnold Stang and Darren McGavin.

 It was adapted for the screen by Walter Newman, Lewis Meltzer and Ben Hecht (uncredited), and directed by Otto Preminger.

 The film's initial release sparked controversy due to its serious, in-depth treatment of the then-taboo subject of drug addiction.
</item 5>

<item 6>
Geoffrey Rush
Geoffrey Roy Rush {'1': ", '2': ", '3': ", '4': "} (born 6 July 1951) is an Australian actor and film producer.

 Rush is the youngest amongst the few people who have won the "Triple Crown of Acting": the Academy Award, the Primetime Emmy Award, and the Tony Award.

 He has won one Academy Award for acting (from four nominations), three British Academy Film Awards (from five nominations), two Golden Globe Awards and four
Screen Actors Guild Awards. Rush is the founding President of the Australian Academy of Cinema and Television Arts and was named the 2012 Australian of the
Year.

 He is also the first actor to win the Academy Award, BAFTA Award, Critics' Choice Movie Award, Golden Globe Award, and Screen Actors Guild Award for a single
performance in film for his performance in "Shine" (1996).
</item 6>

<item 7>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 7>

<item 8>
The Wolf of Wall Street (2013 film)
The Wolf of Wall Street is a 2013 American biographical black comedy crime film directed by Martin Scorsese and written by Terence Winter, based on the memoir
of the same name by Jordan Belfort.

 It recounts Belfort's perspective on his career as a stockbroker in New York City and how his firm Stratton Oakmont engaged in rampant corruption and fraud on
Wall Street that ultimately led to his downfall.

 Leonardo DiCaprio (who was also a producer) stars as Belfort, with Jonah Hill as his business partner and friend Donnie Azoff, Margot Robbie as his wife Naomi
Lapaglia and Kyle Chandler as Patrick Denham, the FBI agent who tries to bring him down.

 Matthew McConaughey, Rob Reiner, Jon Favreau, Joanna Lumley and Jean Dujardin also star.
</item 8>

<item 9>
Blue Collar (film)
Blue Collar is a 1978 American crime drama film directed by Paul Schrader, in his directorial debut.

 It was written by Schrader and his brother Leonard, and stars Richard Pryor, Harvey Keitel and Yaphet Kotto.
</item 9>

<item 10>
Richard Farnsworth
Richard W. Farnsworth (September 1, 1920 – October 6, 2000) was an American actor and stuntman.

 He is best known for his performances in "The Grey Fox" (1982), for which he received a Golden Globe Award nomination, "Anne of Green Gables" (1985), "Misery"
(1990), and "The Straight Story" (1999), for which he received a nomination for the Academy Award for Best Actor.

 His sudden death followed a long struggle with prostate cancer.
</item 10>

<item 11>
Rocky Graziano
Thomas Rocco Barbella (January 1, 1919 – May 22, 1990), better known as Rocky Graziano, was an American professional boxer who held the World Middleweight
title.

 Graziano is considered one of the greatest knockout artists in boxing history, often displaying the capacity to take his opponent out with a single punch.

 He was ranked 23rd on "The Ring" magazine list of the greatest punchers of all time.

 He fought many of the best middleweights of the era including Sugar Ray Robinson.

 His turbulent and violent life story was the basis of the 1956 Oscar-winning drama film, "Somebody Up There Likes Me", based on his 1955 autobiography of the
same title.
</item 11>

<item 12>
Jim Sharman
James David Sharman (born 12 March 1945), the son of boxing tent entrepreneur Jimmy Sharman, is an Australian director and writer for film and stage with more
than 70 productions to his credit.

 He is renowned in Australia for his work as a theatre director from the 1960s to the present, and is best known internationally as the director of the 1973
theatrical hit "The Rocky Horror Show", its film adaptation "The Rocky Horror Picture Show" (1975) and the film's follow-up "Shock Treatment" (1981).
</item 12>

<item 13>
The Life of Emile Zola
The Life of Emile Zola is a 1937 American biographical film about French author Émile Zola, played by Paul Muni and directed by William Dieterle.

 It has the distinction of being the second biographical film to win the Oscar for Best Picture.

 It premiered at the Los Angeles Carthay Circle Theatre to great success both critically and financially.

 Contemporary reviews cited it the best biographical film made up to that time.

 In 2000, it was selected for preservation in the United States National Film Registry by the Library of Congress as being "culturally, historically, or
aesthetically significant".
</item 13>

<item 14>
Rocky V
Rocky V is a 1990 American sports drama film.

 It is the fifth film in the "Rocky" series, written by and starring Sylvester Stallone, and co-starring Talia Shire, Stallone's real-life son Sage, and
real-life boxer Tommy Morrison, with Morrison in the role of Tommy Gunn, a talented yet raw boxer.

 Sage played Robert Balboa, whose relationship with his famous father is explored.

 After Stallone directed the second through fourth films in the series, "Rocky V" saw the return of John G. Avildsen, whose direction of "Rocky" won him an
Academy Award for Best Directing.
</item 14>

<item 15>
The Man from Snowy River (1982 film)
The Man from Snowy River is a 1982 Australian drama film based on the Banjo Paterson poem "The Man from Snowy River".

 The film had a cast including Kirk Douglas in a dual role as the brothers Harrison (a character who appeared frequently in Paterson's poems) and Spur, Jack
Thompson as Clancy, Tom Burlinson as Jim Craig, Sigrid Thornton as Harrison's daughter Jessica, Terence Donovan as Jim's father Henry Craig, and Chris Haywood
as Curly.
</item 15>

<item 16>
Brian Ralston
Brian Ralston (born April 12, 1974) is a composer and musician living in Los Angeles.

 Ralston is a graduate of the University of Arizona and the USC Thornton School of Music Scoring for Motion Pictures and Television program.

 Brian's latest film is the 2017 drama Rose starring Cybill Shepherd, James Brolin and Pam Grier.

 In 2012 he scored the 20th Century Fox inspirational sports film Crooked Arrows, starring Brandon Routh, directed by Steve Rash.

 He has also composed music for the television series "Angel" (Season 4) and scores to the theatrical motion pictures "9/Tenths", directed by Bob Degus
("Pleasantville") starring Gabrielle Anwar, Henry Ian Cusick and Dave Ortiz, the Magnolia Pictures teen heist movie Graduation directed by Mike Mayer and
starring Adam Arkin, Shannon Lucio, Chris Marquette, Riley Smith and Chris Lowell, and the dramatic feature Don't Fade Away directed by Luke Kasdan, starring
Beau Bridges, Mischa Barton and Ryan Kwanten.
</item 16>

<item 17>
Somebody Up There Likes Me (1956 film)
Somebody Up There Likes Me is a 1956 American drama film based on the life of middleweight boxing legend Rocky Graziano.

 Joseph Ruttenberg was awarded a 1956 Oscar in the category of Best Cinematography (Black and White).

 The film also won the Oscar for Best Art Direction (Cedric Gibbons, Malcolm F. Brown, Edwin B. Willis, F. Keogh Gleason).

 It was directed by Robert Wise.
</item 17>

<item 18>
F. Keogh Gleason
Francis Keogh Gleason (April 14, 1906 – December 18, 1982) was a resident set decorator at MGM studios for over 40 years.

 In that time he won 4 Academy Awards (for "An American in Paris" in 1951, "The Bad and the Beautiful" in 1952, "Somebody Up There Likes Me" in 1956 and "Gigi"
in 1958) and was nominated an additional 3 times.

 Gleason graduated from the Minnesota School of Fine Arts (now known as the Minneapolis College of Art and Design) in 1927.
</item 18>

<item 19>
Danny Boyle
Danny Boyle (born 20 October 1956) is an English director, producer, screenwriter and theatre director, known for his work on films including "Shallow Grave",
"Trainspotting", "The Beach", "28 Days Later", "Sunshine", "Slumdog Millionaire", "127 Hours", and "Steve Jobs".

 His debut film "Shallow Grave" won the BAFTA Award for Best British Film.

 Boyle's 2008 film "Slumdog Millionaire" was nominated for ten Academy Awards and won eight, including the Academy Award for Best Director.

 He also won the Golden Globe and BAFTA Award for Best Director.

 Boyle was presented with the Extraordinary Contribution to Filmmaking Award at the 2008 Austin Film Festival, where he also introduced that year's AFF Audience
Award Winner "Slumdog Millionaire".
</item 19>

<item 20>
Howard Rosenman
Howard Rosenman (born February 1, 1945), also known as Zvi Howard Rosenman, is an American producer and motion picture executive.

 He specializes in producing romantic comedy films and documentary films.

 Some of his most popular productions include "Father of the Bride" (1991) starring Steve Martin and Diane Keaton, Joss Whedon's "Buffy the Vampire Slayer"
(1992) and "The Family Man" (2000) starring Nicolas Cage.

 Rosenman's documentary film "" won the Peabody Award and the 1990 Academy Award for Best Documentary Feature; his film "The Celluloid Closet" also won the
Peabody Award.
</item 20>
=== END ITEM id=f4f7a49c3c73a673 ===
