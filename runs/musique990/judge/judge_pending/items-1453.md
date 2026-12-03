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

This file has 2 items.

=== ITEM id=ee59ad1960da3fde ===
Gold sentences and facts:
Sentence 0: Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
  Fact 0.0: Koerner, Ray & Glover was a loose-knit group of three blues musicians.
  Fact 0.1: Koerner, Ray & Glover was from Minneapolis, Minnesota.
  Fact 0.2: John "Spider" Koerner played guitar and sang vocals in Koerner, Ray & Glover.
  Fact 0.3: Dave "Snaker" Ray played guitar and sang vocals in Koerner, Ray & Glover.
  Fact 0.4: Tony "Little Sun" Glover played harmonica in Koerner, Ray & Glover.
  Fact 0.5: Koerner, Ray & Glover were notable figures of the revival of folk music in the 1960s.
  Fact 0.6: Koerner, Ray & Glover were notable figures of the revival of blues in the 1960s.
Sentence 1: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 1.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 1.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 1.2: The Mississippi River flows entirely in the United States.
  Fact 1.3: The Mississippi River's drainage basin reaches into Canada.
  Fact 1.4: The Mississippi River rises in northern Minnesota.
  Fact 1.5: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico.
  Fact 1.6: The Mississippi River's watershed drains all or parts of 31 U.S. states.
  Fact 1.7: The Mississippi River's watershed drains all or parts of 2 Canadian provinces.
  Fact 1.8: The Mississippi River's watershed lies between the Rocky and Appalachian Mountains.
  Fact 1.9: The Mississippi River is the fourth-longest river in the world.
  Fact 1.10: The Mississippi River is the fifteenth-largest river in the world by discharge.
  Fact 1.11: The Mississippi River borders or passes through Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the confluence of the Mississippi River with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 2.3: Minneapolis is abundantly rich in water.
  Fact 2.4: Minneapolis has 13 lakes.
  Fact 2.5: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.6: Many of Minneapolis's lakes and waterways are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 2.7: Minneapolis was once the world's flour milling capital.
  Fact 2.8: Minneapolis was once a hub for timber.
  Fact 2.9: The city of Minneapolis and its surrounding region is the primary business center between Chicago and Seattle.
  Fact 2.10: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.11: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.12: Minneapolis is an integral link to the global economy.
  Fact 2.13: Minneapolis is categorized as a global city.
Sentence 3: Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
  Fact 3.0: Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover.
  Fact 3.1: Lots More Blues, Rags and Hollers was released in 1964.

Retrieved items:
<item 1>
More Blues and the Abstract Truth
More Blues and the Abstract Truth is an album by American jazz composer, conductor and arranger Oliver Nelson featuring performances recorded in 1964 for the
Impulse! label.
</item 1>

<item 2>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 2>

<item 3>
Koerner, Ray & Glover
Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray
on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
</item 3>

<item 4>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 4>

<item 5>
State Line Mob
The State Line Mob was an association of criminal elements that operated in the 1950s and 1960s at the Mississippi–Tennessee state line in Alcorn County,
Mississippi, and McNairy County, Tennessee, along U.S. Route 45. The State Line Mob was involved in bootlegging, gambling, prostitution, tourist fleecing,
robbery, and murder. A few of the members were from Phenix City, Alabama, having been displaced from that town when martial law was declared by the Governor and
the Alabama National Guard attempted to clean the town up.
</item 5>

<item 6>
Where Dead Voices Gather
Where Dead Voices Gather is a book by Nick Tosches. It is, in part, a biography of Emmett Miller, one of the last minstrel singers. Just as importantly, it
depicts Tosches' search for information about Miller, about whom he initially wrote in his book "Country: The Twisted Roots of Rock and Roll". It is also a
study of minstrelsy and its connection to American folk music, country music, the blues and ultimately, rock and roll. In that way, it is a companion volume to
his other books of music journalism, "Country" and "Unsung Heroes of Rock N' Roll".
</item 6>

<item 7>
Southampton
The River Test runs along the western border of the city, separating it from the New Forest. There are bridges over the Test from Southampton, including the
road and rail bridges at Redbridge in the south and the M27 motorway to the north. The River Itchen runs through the middle of the city and is bridged in
several places. The northernmost bridge, and the first to be built, is at Mansbridge, where the A27 road crosses the Itchen. The original bridge is closed to
road traffic, but is still standing and open to pedestrians and cyclists. The river is bridged again at Swaythling, where Woodmill Bridge separates the tidal
and non tidal sections of the river. Further south is Cobden Bridge which is notable as it was opened as a free bridge (it was originally named the Cobden Free
Bridge), and was never a toll bridge. Downstream of the Cobden Bridge is the Northam Railway Bridge, then the Northam Road Bridge, which was the first major
pre-stressed concrete bridge to be constructed in the United Kingdom. The southernmost, and newest, bridge on the Itchen is the Itchen Bridge, which is a toll
bridge.
</item 7>

<item 8>
John T. Loughran Bridge
The John T. Loughran Bridge carries U.S. Route 9W (US 9W) over Rondout Creek between Kingston and Port Ewen, New York, United States. It also crosses over Ferry
Street on the Kingston side. It is located just downriver from the historic Kingston-Port Ewen Suspension Bridge, which carried 9W until the Loughran Bridge was
constructed. It is just upriver from where the Rondout empties into the Hudson River.
</item 8>

<item 9>
Wilber Morris
Wilber Morris recorded widely, and performed with such musicians as Pharoah Sanders, Sonny Simmons, Alan Silva, Joe McPhee, Horace Tapscott, Butch Morris,
Arthur Blythe, Charles Gayle, William Parker, and Billy Bang, Charles Tyler, Dennis Charles, Roy Campbell, Avram Fefer, Alfred 23 Harth, Borah Bergman and
Rashied Ali.
</item 9>

<item 10>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 10>

<item 11>
Smokey and the Bandit
Legendary five - string banjo player Bobby Thompson is also heard prominently towards the end of`` East Bound and Down.'' The soundtrack album was released in
1977 on vinyl, cassette and 8 - track through MCA Records.
</item 11>

<item 12>
Allegheny River
The Allegheny River (/ ˌæləˈɡeɪni / AL - ə - GAY - nee) is a principal tributary of the Ohio River; it is located in the Eastern United States. The Allegheny
River joins with the Monongahela River to form the Ohio River at the ``Point ''of Point State Park in Downtown Pittsburgh, Pennsylvania. The Allegheny River is,
by volume, the main headstream of the Ohio River.
</item 12>

<item 13>
Oxley River
Oxley River, a perennial river of the Tweed River catchment, is located in the Northern Rivers region of New South Wales, Australia.
</item 13>

<item 14>
Bob Franceschini
Bob Franceschini (born 1961) is an American jazz saxophonist, songwriter, and arranger. He also plays clarinet and ethnic flutes. He has appeared on more than
eighty albums of other recording artists, including those of Mike Stern, Paul Simon, and Willie Colón. He, Bob Reynolds and Bob Hemenger have hosted two
saxophone retreats in Nashville called the Inside Outside Saxophone Retreat.
</item 14>

<item 15>
Whiteshell River
The Whiteshell River is one of the major rivers in Whiteshell Provincial Park, in southeastern Manitoba, Canada, near the Ontario border. This river is close to
some petroform sites that are about 2000 years old or older. The name "whiteshell" is in reference to the Meegis or cowry shells used by Ojibwa peoples in their
ceremonies and teachings, especially the Midewiwin, and as recorded in their birch bark scrolls.
</item 15>

<item 16>
Mississippi Joe Callicott
Callicott was born in Nesbit, Mississippi, United States. In 1929 he played second guitar in Garfield Akers' duet recording, "Cottonfield Blues". His "Love Me
Baby Blues" has been covered by various artists, e.g. (under the title of "France Chance") by Ry Cooder. Arhoolie Records recorded Callicott commercially in the
mid-1960s. Some of his 1967 recordings (recorded by the music historian, George Mitchell) were re-released in 2003, on the Fat Possum record label. His best
known recordings are "Great Long Ways From Home" and "Hoist Your Window and Let Your Curtain Down". Callicott also recorded, as noted by one music journalist,
"his lilting "Fare Thee Well Blues.""
</item 16>

<item 17>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 17>

<item 18>
Small Factory
Small Factory was an American indie rock band formed in 1991 and based in Providence, R.I.. The group was well regarded as an exemplar of 1990s indie rock
although they never achieved great success or influence. The band broke up in 1995, and Dave Auchenbach formed Flora Street, while the other two members
continued working together as The Godrays. Phoebe Summersquash later voiced a character on the TV series Downtown, and in 2005 appeared in Sarah Silverman's
film "Jesus Is Magic." Alex Kemp moved to Chicago and formed the band Assassins with Joe Cassidy, Aaron Miller, Merritt Lear and David Golitko. After signing
with the major label Arista, the album was subsequently never released as the label's president L.A. Reid was fired and the holding company, BMG, briefly closed
the company.
</item 18>

<item 19>
Oklahoma City
The city is roughly bisected by the North Canadian River (recently renamed the Oklahoma River inside city limits). The North Canadian once had sufficient flow
to flood every year, wreaking destruction on surrounding areas, including the central business district and the original Oklahoma City Zoo. In the 1940s, a dam
was built on the river to manage the flood control and reduced its level. In the 1990s, as part of the citywide revitalization project known as MAPS, the city
built a series of low-water dams, returning water to the portion of the river flowing near downtown. The city has three large lakes: Lake Hefner and Lake
Overholser, in the northwestern quarter of the city; and the largest, Lake Stanley Draper, in the sparsely populated far southeast portion of the city.
</item 19>

<item 20>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 20>

<item 21>
Walk on the Wild Side (Lou Reed song)
The lyrics, describing a series of individuals and their journeys to New York City, refer to several of the regular ``superstars ''at Andy Warhol's New York
studio, the Factory, namely Holly Woodlawn, Candy Darling, Joe Dallesandro, Jackie Curtis and Joe Campbell (referred to in the song by his nickname Sugar Plum
Fairy). Candy Darling was also the subject of Reed's earlier song for The Velvet Underground,`` Candy Says''.
</item 21>

<item 22>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 22>

<item 23>
Swampy Plain River
Swampy Plain River (and in some places Swampy Plains River), a perennial stream that is part of the Murray catchment within the Murray–Darling basin, is located
in the Snowy Mountains bioregion of New South Wales, Australia.
</item 23>

<item 24>
Living Loud
Living Loud was a recording project featuring bass player and songwriter Bob Daisley, Uriah Heep drummer Lee Kerslake, guitarist Steve Morse of Deep Purple and
Cold Chisel singer Jimmy Barnes. Deep Purple keyboards player Don Airey made a guest appearance.
</item 24>

<item 25>
Cumberland River
Although the Cumberland River basin is predominantly rural, there are also some large cities on the river, including Nashville and Clarksville, both in
Tennessee. In addition, the river system has been extensively developed for flood control, with major dams impounding both the main stem and many of its
important tributaries.
</item 25>

<item 26>
Lots More Blues, Rags and Hollers
Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
</item 26>

<item 27>
Larry Richardson
Larry Richardson (August 9, 1927- June 17, 2007) was an American bluegrass and old time banjoist and guitarist from Galax, Virginia. He is known for his work
with the Lonesome Pine Fiddlers, Bill Monroe and His Bluegrass Boys, and the Blue Ridge Boys.
</item 27>

<item 28>
Sons of the Never Wrong
The Sons of the Never Wrong is a Chicago-based singer/songwriter folk music trio founded in 1992. Current band members are Bruce Roper, Deborah Lader (since
1998), and Sue Demel.
</item 28>

<item 29>
Murrah River
Formed by the confluence of the Mumbulla Creek and Dry River, approximately southeast by south of Quaama, the Murrah River flows generally east, before flowing
into Murrah Lagoon and reaching its mouth into the Tasman Sea of the South Pacific Ocean north of Murrah Beach. The length of the course of the river varies
between and .
</item 29>

<item 30>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 30>

<item 31>
2 Horns / 2 Rhythm
2 Horns / 2 Rhythm is an album by American jazz trumpeter Kenny Dorham featuring performances with Ernie Henry recorded in 1957 and released on the Riverside
label. This was Henry's last recording session.
</item 31>

<item 32>
WRVF
WRVF (101.5 FM, "101.5 The River") is an American adult contemporary music formatted radio station in Toledo, Ohio, owned by iHeartMedia, Inc. (formerly Clear
Channel Communications). The station boasts a signal that covers most of northwestern Ohio and southeastern Michigan and can be heard well in parts of the
Detroit area. The station is audible as far north as Sterling Heights, Michigan, as far east as Sandusky, Ohio, westward almost to the Indiana state line, and
almost as far south as Lima, Ohio. The 101.5 frequency has featured some form of soft music format for decades, evolving from easy listening into mainstream AC.
</item 32>

<item 33>
Since You Been Gone
Rainbow's cover version, released in 1979 with Graham Bonnet on lead vocals, was a Top 10 single in the United Kingdom and was named the 82nd best hard rock
song of all time by VH1. Rainbow's version was used in a 2009 T - Mobile advertisement filmed at Liverpool Street station in London, England.
</item 33>

<item 34>
Blaxland Creek
Blaxland Creek rises in the western suburbs of Sydney, about east south-east of and flows generally north by east, and then north-east by east before reaching
its confluence with South Creek, in the suburb of . The creek has a course of approximately .
</item 34>

<item 35>
Streetlight Manifesto
Streetlight Manifesto is an American Ska punk band from New Brunswick, New Jersey formed in 2002. They released their first album, "Everything Goes Numb", which
was distributed by Victory Records, on August 26, 2003. The band headlined and sold out their first concert at Rutgers University in New Brunswick, New Jersey
on December 9, 2003. Several of Streetlight Manifesto's members were well known in the New Jersey third wave ska community for their roles in past ska punk
bands from that area, primarily Kalnoky's Catch 22 and fellow New Jersey band One Cool Guy.
</item 35>

<item 36>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 36>

<item 37>
That's All Right
Elvis Presley's version was recorded in July 1954. Its catalogue number was Sun 209. The label reads ``That's All Right ''(omitting`` Mama'' from the original
title), and names the performers as Elvis Presley, Scotty and Bill. Arthur Crudup was credited as the composer on the label of Presley's single, but even after
legal battles into the 1970s, was reportedly never paid royalties. An out - of - court settlement was supposed to pay Crudup an estimated $60,000 in back
royalties, but never materialized. Crudup had used lines in his song that had been present in earlier blues recordings, including Blind Lemon Jefferson's 1926
song ``That Black Snake Moan ''.
</item 37>

<item 38>
L.A. Guns
L.A. Guns are an American hard rock band from Los Angeles, California, formed in 1983. As of 2017, the lineup consists of Phil Lewis (lead vocals, rhythm
guitar), Tracii Guns (guitar), Michael Grant (guitar), Johnny Martin (bass, backing vocals) and Shane Fitzgibbon (drums). The first incarnation of the group was
formed by Tracii Guns in 1983 and merged with fellow Los Angeles group Hollywood Rose to form Guns N 'Roses in 1984. In 1985, the group was reformed by Guns and
singer Paul Black adding Mick Cripps and Nickey Alexander. Black would soon be replaced by former Girl singer Phil Lewis while former Faster Pussycat bassist
Kelly Nickels was added to the group. Later, Alexander would be replaced by former W.A.S.P. drummer Steve Riley with this being known as the ``classic lineup
''of L.A. Guns. They achieved moderate chart success in the late 1980s and early 1990s. However, the group went through numerous lineup changes (with Riley
being the most consistent member) and failed to regain mainstream attention.
</item 38>

<item 39>
Barguelonne
The Barguelonne () is a long river in the Lot, Tarn-et-Garonne and Lot-et-Garonne "départements", southwestern France. Its source is near Terry, a hamlet in
Pern. It flows generally southwest. It is a right tributary of the Garonne into which it flows between Golfech and Lamagistère.
</item 39>

<item 40>
Billy Hill (band)
Billy Hill was an American country music group founded by singer/songwriter/guitarists Dennis Robbins, Bob DiPiero and John Scott Sherrill, along with Reno
Kling (bass guitar) and Martin Parker (drums). Before the group's foundation, Robbins had been a member of The Rockets (later The Detroit Wheels), and Kling
played bass for Steve Earle. Sherrill and Robbins alternated as lead vocalists, but credited the frontman role to a fictional character named Billy Hill and
wrote a biography on the character.
</item 40>

<item 41>
Smokey and the Bandit
The theme music, ``East Bound and Down '', was sung and co-written by Reed (credited under his birth name, Jerry Hubbard) and Dick Feller. It became Reed's
signature song and is found on multiple albums, including Country Legends and his live album Jerry Reed: Live Still. In 1991 it was arranged for orchestra by
Crafton Beck and recorded by Erich Kunzel and the Cincinnati Pops Orchestra for their album Down on the Farm. Several other groups, such as US rock band Tonic,
have also covered it. Reed also penned and performed the song for the opening credits, entitled`` The Legend'', which tells of some of The Bandit's escapades
prior to the events of the film, and the ballad ``The Bandit '', which features in several versions in the movie and on the soundtrack. Reed's hit
notwithstanding, Bill Justis is the first name on the credits for the soundtrack as he composed and arranged original music throughout the film. Musicians such
as Beegie Adair and George Tidwell played on the soundtrack as part of long careers in music.
</item 41>

<item 42>
The Music Never Stopped: Roots of the Grateful Dead
The Music Never Stopped: Roots of the Grateful Dead is a 1995 compilation album of songs, performed by the original artists, that the American rock group the
Grateful Dead covered and performed live throughout their career. Several of the tracks on this album can be found on no other compact disc, including "Rain and
Snow" as performed by Obray Ramsey and "Big Railroad Blues" by Cannon's Jug Stompers. The eclectic nature of the Grateful Dead's music is highlighted on this
album with the inclusion of songs from such diverse genres as folk ("Morning Dew", "Goin' Down This Road Feelin' Bad"), the blues ("The Red Rooster", "Turn On
Your Love Light"), country ("Mama Tried", "El Paso"), gospel ("Samson & Delilah"), and straight out rock and roll ("The Promised Land", "Not Fade Away").
</item 42>

<item 43>
Of Rivers and Religion
Of Rivers and Religion is an album by American folk musician John Fahey, released in 1972. It was his first recording on a major label (Reprise Records) and is
credited to John Fahey and His Orchestra. It marked a significant change from Fahey's previous releases, incorporating a backing band and performing songs and
arrangements in a Dixieland jazz style. Although Time picked it as one of the Top Ten albums of 1972, it was also a difficult album to market and had little
enthusiasm at Reprise.
</item 43>

<item 44>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 44>

<item 45>
Live in Oklahoma 1976
Live in Oklahoma 1976 is a live album by the American Funk band Bootsy's Rubber Band. The album was released in 2001 and represents a collaborative effort
between the Funk To The Max label, based in the Netherlands, and Bootzilla Records in the U.S.. The performance was recorded while Bootsy's Rubber Band was the
support act (along with Sly and the Family Stone) for headliners Parliament-Funkadelic.
</item 45>

<item 46>
Boomi River
The Boomi River, an anabranch of the Barwon River and part of the Macintyre catchment within the Murray–Darling basin, is located in the north–western slopes
region of New South Wales, flowing downstream into the South Downs region of Queensland, Australia.
</item 46>

<item 47>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 47>

<item 48>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 48>

<item 49>
A Modern Jazz Symposium of Music and Poetry
A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in
the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's
Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the
basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
</item 49>

<item 50>
Ngaruroro River
The Ngaruroro is one of several rivers that helped form the alluvial Heretaunga Plains at the south end of the coast of Hawke Bay. The course of the Ngaruroro
has changed several times, originally flowing down what is now the Clive River. It changed to much of its present course in 1867 during a major flood. In 1969,
the bottom 4 km of river was diverted more directly to the coast (near Pakowhai Road) in an effort to reduce flooding. The Karamu and Clive remain as rivers,
but drain a smaller catchment.
</item 50>

<item 51>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 51>

<item 52>
Dolores River
The Dolores River is a tributary of the Colorado River, approximately long, in the U.S. states of Colorado and Utah. The river drains a rugged and arid region
of the Colorado Plateau west of the San Juan Mountains. Its name derives from the Spanish "El Rio de Nuestra Señora de Dolores", River of Our Lady of Sorrows.
The river was explored and possibly named by Juan Maria Antonio Rivera during a 1765 expedition from Santa Fe.
</item 52>

<item 53>
Mother-in-Law Lounge
The Mother-in-Law Lounge is a live music venue, pub and a shrine in New Orleans, Louisiana dedicated to the memory of rhythm and blues singer, Ernie K-Doe. It
is at the downtown river corner of Claiborne Avenue and Columbus Street in the 7th Ward of New Orleans. The exterior of the building is decorated with colorful
murals depicting K-Doe and other prominent figures in New Orleans music, especially people who collaborated with K-Doe.
</item 53>

<item 54>
Montana
Montana contains thousands of named rivers and creeks, 450 miles (720 km) of which are known for "blue-ribbon" trout fishing. Montana's water resources provide
for recreation, hydropower, crop and forage irrigation, mining, and water for human consumption. Montana is one of few geographic areas in the world whose
rivers form parts of three major watersheds (i.e. where two continental divides intersect). Its rivers feed the Pacific Ocean, the Gulf of Mexico, and Hudson
Bay. The watersheds divide at Triple Divide Peak in Glacier National Park.
</item 54>

<item 55>
Mississippi River
The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system.
Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320
miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S.
states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the
world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas,
Mississippi, and Louisiana.
</item 55>

<item 56>
Ohio River
The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its
length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the
Mississippi River at the city of Cairo, Illinois.
</item 56>

<item 57>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 57>

<item 58>
Petroleum Street Bridge
The Petroleum Street Bridge is a girder bridge connecting the North Side and South Side neighborhoods of Oil City, Pennsylvania and crosses the Allegheny River.
The bridge sits just downstream from the confluence of Oil Creek and the Allegheny River. The 1995 structure carries two lanes of U.S. Route 62 and was built
during a decade of major refurbishments of Upper Allegheny crossings. Previously, a 1910 truss bridge stood on the site; this structure replaced an earlier
wooden bridge.
</item 58>

<item 59>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 59>

<item 60>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is long, and its largest tributary is the Snake River. Its drainage basin is roughly the size of France and extends
into seven US states and a Canadian province. The fourth-largest river in the United States by volume, the Columbia has the greatest flow of any North American
river entering the Pacific.
</item 60>

<item 61>
Bowling for Soup
Burney and Chandler soon formed the Folkadots, while Wiseman formed Gary & the Wiseman. Burney and Chandler, along with Morrill, also formed the band Slaw.
Around this time, Reddick formed the band Terminal Seasons. Not too long after, Jaret Reddick and Lance Morrill formed coolfork!, which Chris Burney later
joined. The band was in full swing by 1993, playing such venues as the Refuge. A few months later, after forming a band called Rubberneck, the group took the
name Bowling for Soup (inspired by Bowling for Dollars) in 1994, and the band was officially formed in Wichita Falls on June 4, 1994 by Jaret Reddick (lead
vocals, guitar), Chris Burney (guitar, backing vocals), Erik Chandler (bass, backing vocals, acoustic guitar), and Lance Morrill (drums, percussion, backing
vocals). Morrill left the band in 1998 (on good terms) and was replaced by friend Gary Wiseman of Gary and the Wisemen. The band's name was derived from a
comedy act by Steve Martin.
</item 61>

<item 62>
These Are the Vistas
These Are the Vistas was the second studio album released by the jazz trio The Bad Plus, and the band's first album for a major label (Columbia Records). The
album was the listening public's first widespread opportunity to hear the band, which Jim Fusilli of the "Wall Street Journal" called a "jazz power trio with a
rock-and-roll heart." The album features several cover songs: Nirvanas "Smells Like Teen Spirit," Blondies "Heart of Glass," and Aphex Twins "Flim". In November
2009, NPR's "All Songs Considered" selected the album as one of the 50 "most important" recordings of the decade.
</item 62>

<item 63>
Live at Memory Lane
Live at Memory Lane is a live album by jazz cornetist Nat Adderley released on the Atlantic label featuring performances by Adderley's Quintet with Joe
Henderson, Joe Zawinul, Victor Gaskin, and Roy McCurdy.
</item 63>

<item 64>
Bowling Green Ballpark
Bowling Green Ballpark was designed by architectural firm DLR Group. The outfield wall in Bowling Green Ballpark is unique in that it is concave in right-center
because of the shape of a pre-existing road behind the field. The large video board in right-center includes a 16-foot by 32-foot video screen. Embedded in the
left field wall is a 6-foot by 68-foot LED display board, behind which is a picnic area. There are two grass lawn seating areas- one in left-center and one at
the right field line. The kids play area boasts an inflatable customized with the Hot Rods' logo, a carousel, and a playground. The Reinhart Club is a bar
located on suite level directly behind home plate. Also on the suite level are 10 suites, the Hall of Fame suite, and a party deck, The Coca-Cola Deck.
</item 64>

<item 65>
K. B. Blues
K. B. Blues is an album by guitarist Kenny Burrell recorded in 1957 and originally released on the Japanese Blue Note label in 1979. The tracks were reissued on
CD as part of "" but incorrectly identified as being recorded in 1956.
</item 65>

<item 66>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 66>

<item 67>
She's a Rainbow
London Genre Psychedelic pop baroque pop psychedelic rock Length 2: 48 (US promo single edit) 4: 10 (US single) 4: 35 (album version) Label London (US) Decca
(UK) Songwriter (s) Jagger / Richards Producer (s) The Rolling Stones The Rolling Stones US singles chronology ``In Another Land ''(1967)`` She's a Rainbow''
(1967) ``Jumpin 'Jack Flash ''(1968) Their Satanic Majesties Request track listing 10 tracks Side one`` Sing This All Together'' ``Citadel ''`` In Another
Land'' ``2000 Man ''`` Sing This All Together (See What Happens)'' Side two ``She's a Rainbow ''`` The Lantern'' ``Gomper ''`` 2000 Light Years from Home'' ``On
with the Show ''
</item 67>

<item 68>
Winhill/Losehill
Winhill/Losehill is a Swedish six-member musical band from Umeå, Sweden led by vocalist Jonas Svennem Lundberg. The band's name is taken from two mountains
located in the English village of Hope, Derbyshire, namely Win Hill and Lose Hill. It is a tribute to the location where Jonas Svennem Lundberg took part in a
folk music camp at a younger age.
</item 68>

<item 69>
The Little Orchestra Society
The Little Orchestra Society is an American orchestra based at 330 West 42nd Street, 12th Floor, in New York City. It was founded in 1947 by Thomas Scherman,
who served as its conductor until his death in 1979. From 1979 to 2011 the Orchestra was led by Dino Anagnost. Its membership has ranged between 45 and 60
musicians. The orchestra's name is borrowed from The Little Orchestra of London, which was formed by Felix Mendelssohn during the Bach Revival. In 2013, the
Orchestra named James Judd its new Music Director.
</item 69>

<item 70>
Mzingwane River
The Mzingwane River, formerly known Umzingwane River as or Umzingwani River is a major left-bank tributary of the Limpopo River in Zimbabwe. It rises near Fort
Usher, Matobo District, south of Bulawayo and flows into the Limpopo River near Beitbridge, downstream of the mouth of the Shashe River and upstream of the
mouth of the Bubye River.
</item 70>

<item 71>
Hocking River
The Hocking River (formerly the Hockhocking River) is a right tributary of the Ohio River in southeastern Ohio in the United States.
</item 71>

<item 72>
Richmond, Virginia
Richmond's original street grid, laid out in 1737, included the area between what are now Broad, 17th, and 25th Streets and the James River. Modern Downtown
Richmond is located slightly farther west, on the slopes of Shockoe Hill. Nearby neighborhoods include Shockoe Bottom, the historically significant and
low-lying area between Shockoe Hill and Church Hill, and Monroe Ward, which contains the Jefferson Hotel. Richmond's East End includes neighborhoods like
rapidly gentrifying Church Hill, home to St. John's Church, as well as poorer areas like Fulton, Union Hill, and Fairmont, and public housing projects like
Mosby Court, Whitcomb Court, Fairfield Court, and Creighton Court closer to Interstate 64.
</item 72>

<item 73>
Taggerty River
The Taggerty River, a minor inland perennial river of the Goulburn Broken catchment, part of the Murray-Darling basin, is located in the lower South Eastern
Highlands bioregion and Northern Country/North Central regions of the Australian state of Victoria. The headwaters of the Taggerty River rise on the
northwestern slopes of the Yarra Ranges, below Lake Mountain and descend to flow into the Steavenson River near .
</item 73>

<item 74>
Maria River (Australia)
Maria River, a watercourse of the Hastings River catchment, is located in the Mid North Coast region of New South Wales, Australia.
</item 74>

<item 75>
Cedar Creek (Dix River tributary)
Cedar Creek, located in Lincoln County in south-central Kentucky, USA, is an tributary to the Dix River. Via the Dix, Kentucky and Ohio rivers, it is part of
the Mississippi River watershed. In 2002, a section of Cedar Creek was impounded to form Cedar Creek Lake.
</item 75>

<item 76>
Tennessee
Stretching west from the Blue Ridge for approximately 55 miles (89 km) is the Ridge and Valley region, in which numerous tributaries join to form the Tennessee
River in the Tennessee Valley. This area of Tennessee is covered by fertile valleys separated by wooded ridges, such as Bays Mountain and Clinch Mountain. The
western section of the Tennessee Valley, where the depressions become broader and the ridges become lower, is called the Great Valley. In this valley are
numerous towns and two of the region's three urban areas, Knoxville, the 3rd largest city in the state, and Chattanooga, the 4th largest city in the state. The
third urban area, the Tri-Cities, comprising Bristol, Johnson City, and Kingsport and their environs, is located to the northeast of Knoxville.
</item 76>

<item 77>
End of the Line (Traveling Wilburys song)
``End of the Line ''is the last track from the Traveling Wilburys' first album, Volume 1, released in 1988. It was also issued as the band's second single, in
January 1989. The song's riding - on - the - rails rhythm suggests its theme and the on - the - move nature of the group. It features all the Wilburys
(excluding Bob Dylan, who was on tour at the time) as lead singers; George Harrison, Jeff Lynne and Roy Orbison sing the choruses in turn, while Tom Petty sings
the verses. The song was mainly written by Harrison and was assigned to his publishing company. In keeping with the collaborative concept behind the Wilburys
project, however, all five members received a songwriting credit.
</item 77>

<item 78>
Vince Herman
Vince Herman is a guitarist and singer and songwriter best known for being one of the founding members of Leftover Salmon. Leftover Salmon started in 1989 as
somewhat of a melding of the Left Hand String Band and the Salmonheads, and became more and more popular over the sixteen years that followed. The band decided
to go their separate ways in 2005, but still play together (billed as Leftover Salmon) on occasion. Since the hiatus, Herman formed a new band named Great
American Taxi, who released their debut album in 2007. GAT toured extensively and garnered a following, with hijinx such as joining Peter Rowan on stage,
playing a Ficus tree for Moonalice. Often when finishing the first jam of the night he tells the crowd "I feel a hell of a lot more like I do now than I did a
few minutes ago". Vince toured with GAT until the Leftover Salmon tours called Vince away in 2013. Rumor has it you can find him playing in Oregon these days.
Great American Taxi is an ever evolving band with the likes of Todd Snider and Tim Carbone taking the stage since Vince's departure.
</item 78>

<item 79>
Little Crooked Run
Little Crooked Run is a tributary of Tomhicken Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North
Union Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. The
main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pottsville Formation and the main soil is the Hazleton soil.
</item 79>

<item 80>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 80>

<item 81>
Ohio River
The 1768 Treaty of Fort Stanwix opened Kentucky to colonial settlement and established the Ohio River as a southern boundary for American Indian territory. In
1774, the Quebec Act restored the land east of the Mississippi River and north of the Ohio River to Quebec, in effect making the Ohio the southern boundary of
Canada. This appeased the Canadien British subjects but angered the Thirteen Colonies. Lord Dunmore's War south of the Ohio river also contributed to giving the
land north to Quebec to stop further encroachment of the British colonials on native land. During the American Revolution, in 1776 the British military engineer
John Montrésor created a map of the river showing the strategic location of Fort Pitt, including specific navigational information about the Ohio River's rapids
and tributaries in that area. However, the Treaty of Paris (1783) gave the entire Ohio Valley to the United States.
</item 81>

<item 82>
Big Blue Note
"Big Blue Note" is a song co-written and recorded by American country music artist Toby Keith. It was released in September 2005 as the third and final single
from Keith's album "Honkytonk University". It peaked at number 5 on the United States country charts. Partway through the single's release, DreamWorks Records
closed its country division, so Keith promoted the album via his own label, Show Dog Nashville. Keith wrote the song with Scotty Emerick.
</item 82>

<item 83>
Seattle
Seattle is considered the home of grunge music, having produced artists such as Nirvana, Soundgarden, Alice in Chains, Pearl Jam, and Mudhoney, all of whom
reached international audiences in the early 1990s. The city is also home to such varied artists as avant-garde jazz musicians Bill Frisell and Wayne Horvitz,
hot jazz musician Glenn Crytzer, hip hop artists Sir Mix-a-Lot, Macklemore, Blue Scholars, and Shabazz Palaces, smooth jazz saxophonist Kenny G, classic rock
staples Heart and Queensrÿche, and alternative rock bands such as Foo Fighters, Harvey Danger, The Presidents of the United States of America, The Posies,
Modest Mouse, Band of Horses, Death Cab for Cutie, and Fleet Foxes. Rock musicians such as Jimi Hendrix, Duff McKagan, and Nikki Sixx spent their formative
years in Seattle.
</item 83>

<item 84>
John Mayer
Around this time Mayer announced that he was "closing up shop on acoustic sensitivity".  In the spring of 2005, Mayer formed the John Mayer Trio with bassist
Pino Palladino and drummer Steve Jordan, both of whom he had met through studio sessions. The trio combined blues and rock music. In October 2005 they opened
for the Rolling Stones and that November released a live album called Try! The band took a break in mid-2006.
</item 84>

<item 85>
Eugene P. Ruehlmann
Born in Cincinnati, Ohio, Ruehlmann served in the United States Marine Corps during World War II. Ruehlmann then received his bachelor's degree from the
University of Cincinnati and his law degree from Harvard Law School. He then practiced law. In 1959, Ruehlmann was elected to the Cincinnati City Council and
then served as Mayor of Cincinnati from 1967 to 1971. During his tenure as mayor he oversaw the building of Riverfront Stadium and helped bring the Cincinnati
Bengals to the city. He also made significant efforts to reach out to African American communities in the wake of race riots in 1967. He was a member of the
Republican Party. He died in Cincinnati, Ohio.
</item 85>

<item 86>
Rio (song)
Director Russell Mulcahy filmed the vivid music video for ``Rio '', which featured iconic images of the band in Antony Price suits, singing and playing around
on a yacht speeding over the crystal blue Caribbean Sea. Short segments show band members trying to live out their assorted daydreams, only to be teased,
tormented, and made fools of by a body - painted vixen Reema Ruspoli.
</item 86>

<item 87>
Ngunguru River
The Ngunguru River is a river of the Northland Region of New Zealand's North Island. It initially flows southwest before turning east to flow into a long, wide
estuary which empties into Ngunguru Bay to the northwest of Whangarei. The town of Ngunguru sits on the estuary's north bank at its opening to the bay.
</item 87>

<item 88>
Cincinnati Southern Bridge
The Cincinnati Southern Bridge, officially the Cincinnati Southern Railroad Swinging Truss Bridge, is a swing bridge that carries the Norfolk Southern Railway
over the Ohio River between Cincinnati, Ohio and Ludlow, Kentucky in the United States. The bridge is composed of four through truss spans: a main span on the
northern side of the bridge, a currently unused swing span on the southern side, and two additional spans over the main shipping channels in the center of the
bridge. The bridge crosses the Ohio River just downstream from downtown Cincinnati, and can be seen clearly from the lower level of the nearby Brent Spence
Bridge.
</item 88>

<item 89>
Mummel River
Mummel River, a watercourse of the Manning River catchment, is located in the Northern Tablelands and Mid North Coast districts of New South Wales, Australia.
</item 89>

<item 90>
Unmistakably Lou
Unmistakably Lou is an album by American R&B singer Lou Rawls, released in 1977 on the Philadelphia International Records label. It was Rawls' second PIR album
and performed respectably (#14 R&B and #41 pop), although its sales fell well short of his 1976 PIR debut "All Things in Time". Only one single, "See You When I
Git There", was released from the album in the US; alongside "You'll Never Find Another Love Like Mine" and "Lady Love", it remains one of Rawls' best-known PIR
songs. Like its predecessor, "Unmistakably Lou" is a well-regarded album for its mix of high-quality Philadelphia soul songs and other more jazz-influenced
tracks (atypical and distinctive for a PIR production). Rawls won the Grammy Award for Best Male R&B Vocal Performance for the album in 1978.
</item 90>

<item 91>
Dru Hill
After the group signed to Island Records, the label suggested they change their name from Legacy to Dru Hill after Druid Hill Park, a popular park on the west
side of Baltimore, the name of which is pronounced "Dru Hill" in the local Baltimore accent. A dragon is used as a logo for the group.
</item 91>

<item 92>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 92>

<item 93>
Swannanoa River
The Swannanoa River flows through the Swannanoa Valley of western North Carolina, and is a major tributary to the French Broad River. It begins at its
headwaters in Black Mountain, NC, however, it also has a major tributary near its headwaters: Flat Creek, which begins on the slopes of Mount Mitchell. The
Swannanoa River ends when it meets the French Broad at Biltmore Estate in Asheville. The river is 22 miles or 35 kilometers long, and it flows entirely within
the geographical boundaries of Buncombe County. It is a valuable resource to the county, providing drinking water to the Asheville metropolitan area, and
numerous recreational opportunities. In September 2004, massive rains from the remnants of Hurricane Frances and Hurricane Ivan caused the Swannanoa to flood,
causing major damage to the Biltmore Village section of Asheville, and to the other communities that it flows through.
</item 93>

<item 94>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 94>

<item 95>
Montevideo
In Montevideo, as throughout the Rio de Plata region, the most popular forms of music are tango, milonga and vals criollo. Many notable songs originated in
Montevideo including "El Tango supremo", La Cumparsita", La Milonga", "La Puñalada" and "Desde el Alma", composed by notable Montevideo musicians such as
Gerardo Matos Rodríguez, Pintín Castellanos and Rosita Melo. Tango is deeply ingrained in the cultural life of the city and is the theme for many of the bars
and restaurants in the city. Fun Fun' Bar, established in 1935, is one of the most important places for tango in Uruguay as is El Farolito, located in the old
part of the city and Joventango, Café Las Musas, Garufa and Vieja Viola. The city is also home to the Montevideo Jazz Festival and has the Bancaria Jazz Club
bar catering for jazz enthusiasts.
</item 95>

<item 96>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 96>

<item 97>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 97>

<item 98>
Multidirection
Multidirection is the second album by American jazz pianist Kenny Cox featuring performances recorded in 1969 and released on the Blue Note label. The album was
reissued as bonus tracks with Cox's first Blue Note album "Introducing Kenny Cox".
</item 98>

<item 99>
Little River (Wingecarribee)
The Little River, a watercourse that is part of the Hawkesbury-Nepean catchment, is located in the Southern Highlands region of New South Wales, Australia.
</item 99>

<item 100>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 100>
=== END ITEM id=ee59ad1960da3fde ===

=== ITEM id=a365e5e267b04766 ===
Gold sentences and facts:
Sentence 0: Helen Pitts Douglass (1838–1903) was an American suffragist and abolitionist, known for being the second wife of Frederick Douglass. She also created the Frederick Douglass Memorial and Historical Association.
  Fact 0.0: Helen Pitts Douglass lived from 1838 to 1903.
  Fact 0.1: Helen Pitts Douglass was an American suffragist and abolitionist.
  Fact 0.2: Helen Pitts Douglass was the second wife of Frederick Douglass.
  Fact 0.3: Helen Pitts Douglass created the Frederick Douglass Memorial and Historical Association.
Sentence 1: The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass. The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all, and we are all Brethren. ''
  Fact 1.0: The North Star was a nineteenth-century anti-slavery newspaper.
  Fact 1.1: The North Star was published from the Talman Building in Rochester, New York.
  Fact 1.2: Abolitionist Frederick Douglass published The North Star.
  Fact 1.3: The North Star commenced publication on December 3, 1847.
  Fact 1.4: The North Star ceased publication as The North Star in June 1851.
  Fact 1.5: In June 1851, The North Star merged with Gerrit Smith's Liberty Party Paper, which was based in Syracuse, New York, to form Frederick Douglass' Paper.
  Fact 1.6: The North Star's slogan was 'Right is of no Sex -- Truth is of no Color -- God is the Father of us all, and we are all Brethren.'

Retrieved items:
<item 1>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 1>

<item 2>
Margaret Knox
Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman and the second wife of Scottish reformer John Knox, whom she married when she was 17
years old and he 54. The marriage caused consternation from Mary, Queen of Scots, as the couple had married without having obtained royal consent.
</item 2>

<item 3>
Helen Pitts Douglass
Helen Pitts Douglass (1838–1903) was an American suffragist and abolitionist, known for being the second wife of Frederick Douglass. She also created the
Frederick Douglass Memorial and Historical Association.
</item 3>

<item 4>
Charles Chauncey Burr
Charles Chauncey Burr (1817–1883) was an American journalist, author, and publisher. A native of Maine, he became an intimate friend of Edgar Allan Poe and his
family, and published a number of magazines and newspapers.
</item 4>

<item 5>
William Cooper Nell
William Cooper Nell (December 16, 1816 – May 25, 1874) was an African-American abolitionist, journalist, publisher, author, and civil servant of Boston,
Massachusetts, who worked for integration of schools and public facilities in the state. Writing for abolitionist newspapers "The Liberator" and "The North
Star", he helped publicize the anti-slavery cause. He published the "North Star" from 1847 to 18xx, moving temporarily to Rochester, New York.
</item 5>

<item 6>
The North Star (anti-slavery newspaper)
The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass.
The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in
Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all,
and we are all Brethren. ''
</item 6>

<item 7>
Mary Birdsall
Mary B. Thistlethwaite Birdsall (1828–1894) was born in Pennsylvania to English immigrants. She grew up on a farm near Richmond, Indiana, where she married
Thomas Birdsall in 1848. They had three sons together. She was a journalist, a suffragist, and a temperance worker. She began her journalism career as the
woman's editor at the "Indiana Farmer" newspaper. For about five years she owned "The Lily", a newspaper for women, which she purchased from suffragist Amelia
Bloomer in 1854. She helped organize the second women's rights convention in Indiana. At that Indiana Convention in 1852, she was elected to be secretary for
the newly formed Indiana Woman's Suffrage Association (IWSA), eventually becoming president of the organization. Birdsall was a vice-president at the fourth
National Women's Rights Convention in Cleveland, Ohio, in 1853. She was among the first three women to address the Indiana legislature to present the 1859
Women's Rights Petition, speaking for a half-hour in support of women's suffrage.
</item 7>

<item 8>
Sarah Burney
Sarah Harriet Burney (29 August 1772 – 8 February 1844) was an English novelist, the daughter of musicologist and composer Charles Burney, and half-sister of
the novelist and diarist Frances Burney (Madame d'Arblay). She had some intermittent success with her novels.
</item 8>

<item 9>
Susan Paul
Susan Paul (1809–1841) was an African-American abolitionist from Boston, Massachusetts. A primary school teacher and member of the Boston Female Anti-Slavery
Society, Paul also wrote the first biography of an African American published in the United States. The book, "Memoir of James Jackson", was published in 1835.
</item 9>

<item 10>
Harriet Arbuthnot
Born into the periphery of the British aristocracy and married to a politician and member of the establishment, she was perfectly placed to meet all the key
figures of the Regency and late Napoleonic eras. Recording meetings and conversations often verbatim, she has today become the "Mrs. Arbuthnot" quoted in many
biographies and histories of the era. Her observations and memories of life within the British establishment are not confined to individuals but document
politics, great events and daily life with an equal attention to detail, providing historians with a clear picture of the events described. Her diaries were
themselves finally published in 1950 as The Journal of Mrs Arbuthnot.
</item 10>
=== END ITEM id=a365e5e267b04766 ===
