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

This file has 1 items.

=== ITEM id=2079d051e2a090ff ===
Gold sentences and facts:
Sentence 0: Change of Heart is a 1978 album by Eric Carmen. It was his third solo LP, and reached #137 on the "Billboard" album chart.
  Fact 0.0: Change of Heart is a 1978 album by Eric Carmen.
  Fact 0.1: Change of Heart was Eric Carmen's third solo LP.
  Fact 0.2: Change of Heart reached #137 on the Billboard album chart.
Sentence 1: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 1.0: The Definitive Collection is a 1997 greatest hits compilation album.
  Fact 1.1: The Definitive Collection compiles all the singles released by Eric Carmen.
  Fact 1.2: Eric Carmen is a singer-songwriter from Cleveland, Ohio.
  Fact 1.3: The Definitive Collection features five hits by the Raspberries.
  Fact 1.4: The Raspberries are a power pop group which Eric Carmen led in the early 1970s.
  Fact 1.5: The Definitive Collection contains Eric Carmen's versions of two major hits which he wrote for Shaun Cassidy.
  Fact 1.6: The Definitive Collection contains two popular songs from the movie 'Dirty Dancing'.
  Fact 1.7: The Definitive Collection contains Eric Carmen's greatest hit, 'All By Myself'.
Sentence 2: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 2.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina.
  Fact 2.1: Gold Hill is near the Cabarrus County line.
  Fact 2.2: Gold Hill is situated near the Yadkin River.
  Fact 2.3: Gold Hill is served by U.S. Highway 52.
  Fact 2.4: Gold Hill is served by Old Beatty Ford Road.
  Fact 2.5: Gold was found in Gold Hill in the 19th century.
  Fact 2.6: Gold Hill is outside Salisbury.
Sentence 3: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 3.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States.
  Fact 3.1: Cleveland had a population of 871 at the 2010 census.

Retrieved items:
<item 1>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 1>

<item 2>
List of counties in Maine
This is a list of the sixteen counties in the U.S. state of Maine. Before statehood, Maine was officially part of the state of Massachusetts and was called the
District of Maine. Maine was granted statehood on March 15, 1820 as part of the Missouri Compromise. Nine of the sixteen counties had their borders defined
while Maine was still part of Massachusetts, and hence are older than the state itself. Even after 1820, the exact location of the northern border of Maine was
disputed with Britain, until the question was settled and the northern counties signed their final official form, the Webster - Ashburton Treaty, signed in
1842. Almost all of Aroostook County was disputed land until the treaty was signed.
</item 2>

<item 3>
Some Hearts Are Diamonds
Some Hearts Are Diamonds is the second solo album by Chris Norman, released in 1986 by Hansa Records. Dieter Bohlen, formerly of Modern Talking, produced the
album and wrote several of the songs.
</item 3>

<item 4>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 4>

<item 5>
Antelope Wells, New Mexico
Antelope Wells is a small unincorporated community in Hidalgo County, New Mexico, United States. The community is located along the Mexico – United States
border, in the New Mexico Bootheel region, located across the border from the small settlement of El Berrendo, Chihuahua, Mexico. Despite its name, there are
neither antelope nor wells in the area. The name comes from an old ranch, located north of the current community. The only inhabitants of the community are
United States Customs and Border Protection employees.
</item 5>

<item 6>
You Take My Heart Away
You Take My Heart Away is the 22nd studio album from Shirley Bassey, released in 1977 on the United Artists Records label. The album peaked at #34 in the UK
album chart.
</item 6>

<item 7>
Million Dollar Baby
Margo Martindale as Earline Fitzgerald, Maggie's selfish mother. Riki Lindhome as Mardell Fitzgerald, Maggie's welfare - cheating sister. Michael Peña as Omar,
a boxer and Shawrelle's best friend. Benito Martinez as Billie's manager Grant L. Roberts as Billie's cut man, (trainer) trained Hilary Swank off screen for her
Academy Award - winning role Bruce MacVittie as Mickey Mack, a rival of Dunn. David Powledge as Counterman at Diner Joe D'Angerio as Cut Man Aaron Stretch as
Himself Don Familton as Ring Announcer
</item 7>

<item 8>
Claridon, Marion County, Ohio
Claridon is an unincorporated community in Marion County, Ohio, United States. Claridon is located on Ohio State Route 95, east of Marion, between Marion and
Mt. Gilead. The community is served by River Valley Local School District.
</item 8>

<item 9>
You'll Be in My Heart
``You'll Be in My Heart ''Single by Phil Collins from the album Tarzan: An Original Walt Disney Records Soundtrack B - side`` Trashin 'the Camp'' Released June
15, 1999 Format CD single Recorded 1998 Genre Pop rock Length 4: 17 Label Walt Disney Songwriter (s) Phil Collins Producer (s) Phil Collins, Rob Cavallo Phil
Collins singles chronology ``True Colors ''(1998)`` You'll Be in My Heart'' (1999) ``Strangers Like Me ''(1999)
</item 9>

<item 10>
Horse with a Heart
Horse with a Heart is the first studio album by Altan, released in May 1989 on the Green Linnet Records label.
</item 10>

<item 11>
What's in Our Heart
What's in Our Heart is an album by American country music artists George Jones and Melba Montgomery released in 1963 on United Artists Records.
</item 11>

<item 12>
Chasing Cars
The song was featured in the 2016 documentary Holy Hell about the 1980s West Hollywood cult Buddhafield and its allegedly manipulative and abusive leader. The
song plays on toward the end of the documentary as ex-members of the cult are seen dancing in a field and while crying. The song is referenced by Ed Sheeran in
his song ``All of the Stars ''. Grey's Anatomy Season 7, Episode 18,`` Song Beneath the Song'', featured characters singing ``Chasing Cars ''in a musical
episode.
</item 12>

<item 13>
Random Hearts
Random Hearts is a 1999 American romantic drama film directed by Sydney Pollack and starring Harrison Ford and Kristin Scott Thomas. Based on the 1984 novel of
the same name by Warren Adler, the film is about a police officer and a Congresswoman who discover that their spouses were having an affair prior to being
killed in an air disaster.
</item 13>

<item 14>
Up Where We Belong
``Up Where We Belong ''is a song written by Jack Nitzsche, Buffy Sainte - Marie and Will Jennings that was recorded by Joe Cocker and Jennifer Warnes for the
1982 film An Officer and a Gentleman. It reached record stores in July of that year to coincide with the release of the film. The song is about the belief that
love can withstand the struggles of a relationship and make it stronger.
</item 14>

<item 15>
Doe Hill, Virginia
Doe Hill is an unincorporated community in Highland County, Virginia, United States. Doe Hill is located southwest of the border with West Virginia on State
Route 654. Doe Hill has a post office with ZIP code 24433. The community was named for the great number of does that could be seen in the nearby hills in
earlier times.
</item 15>

<item 16>
Falling Waters, West Virginia
Falling Waters is a census-designated place (CDP) on the Potomac River in Berkeley County, West Virginia. It is located along Williamsport Pike (US 11) north of
Martinsburg. According to the 2010 census, Falling Waters has a population of 876. An 1887 "Scientific American" article claimed that the first U.S. railroad
was built in Falling Waters in 1814.
</item 16>

<item 17>
'Til I Gain Control Again
``'Til I Gain Control Again ''is a country song written by Rodney Crowell and originally recorded by Emmylou Harris in 1975. The song was included on her 1975
studio album Elite Hotel and was performed by Alison Krauss in 2016 as part of a tribute album to Harris titled: The Life & Songs of Emmylou Harris. The song
was covered by Willie Nelson on his`` Greatest Hits (& Some That Will Be)'', a compilation album by country artist Willie Nelson released in 1981 as a double -
LP. The song was later covered by Crystal Gayle in 1982 and Blue Rodeo in 1993. Crowell recorded his own version of the song on his 1981 self - titled album. It
was also covered by Van Morrison on his Pay the Devil Album out in 2006. The gothic band This Mortal Coil covered this song on their album Blood released on
April 22, 1991.
</item 17>

<item 18>
Frozen Run
Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township.
The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of
the watershed are impaired due to siltation. The stream has several unnamed tributaries.
</item 18>

<item 19>
Smokey and the Bandit
The theme music, ``East Bound and Down '', was sung and co-written by Reed (credited under his birth name, Jerry Hubbard) and Dick Feller. It became Reed's
signature song and is found on multiple albums, including Country Legends and his live album Jerry Reed: Live Still. In 1991 it was arranged for orchestra by
Crafton Beck and recorded by Erich Kunzel and the Cincinnati Pops Orchestra for their album Down on the Farm. Several other groups, such as US rock band Tonic,
have also covered it. Reed also penned and performed the song for the opening credits, entitled`` The Legend'', which tells of some of The Bandit's escapades
prior to the events of the film, and the ballad ``The Bandit '', which features in several versions in the movie and on the soundtrack. Reed's hit
notwithstanding, Bill Justis is the first name on the credits for the soundtrack as he composed and arranged original music throughout the film. Musicians such
as Beegie Adair and George Tidwell played on the soundtrack as part of long careers in music.
</item 19>

<item 20>
Stoney Creek Township, Randolph County, Indiana
Stoney Creek Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 990 and it contained 425 housing units.
</item 20>

<item 21>
Where the Fast Lane Ends
Where the Fast Lane Ends is the 12th country studio album by the American country music group The Oak Ridge Boys, released via MCA Records in 1987. The album
features the singles "This Crazy Love" and "It Takes a Little Rain (To Make Love Grow)".
</item 21>

<item 22>
Home Alone Tonight
``Home Alone Tonight ''is a song recorded by American country music artist Luke Bryan as a duet with Karen Fairchild of American country music group Little Big
Town for his fifth studio album, Kill the Lights (2015). Upon the release of the album, the song entered the Billboard Hot Country Songs chart at number 33 on
the strength of digital downloads. It was serviced to American country radio on November 23, 2015 as the album's third official single.
</item 22>

<item 23>
Picture (song)
``Picture ''is a duet written by American music artists Kid Rock and Sheryl Crow, released on November 12, 2002 as the fourth single and ninth track from Kid
Rock's 2001 album Cocky. The original recording on the album is performed by Kid Rock and Sheryl Crow. Rock re-recorded the song for the radio with alternative
country singer Allison Moorer because Atlantic was initially unable to get the rights from Crow's label to release the album version as a single. When the
Moorer version was released, some radio stations began playing the Crow version instead, leading Billboard to credit the song variously to Kid Rock featuring
Sheryl Crow or Allison Moorer. The song was a commercial and critical success and was nominated for Vocal Event of The Year at the 2003 Country Music
Association awards.
</item 23>

<item 24>
Heart of Glass (film)
Heart of Glass () is a 1976 German film directed and produced by Werner Herzog, set in 18th century Bavaria. The film was written by Herzog, based partly on a
story by Herbert Achternbusch. The main character is Hias, based on the legendary Bavarian prophet Mühlhiasl.
</item 24>

<item 25>
Out of the Woods (song)
The accompanying music video directed by Joseph Kahn premiered on Dick Clark's New Year's Rockin 'Eve with Ryan Seacrest on ABC on December 31, 2015. It marked
Swift's and Kahn's fourth collaboration in 1989 following ``Blank Space '',`` Bad Blood'' and ``Wildest Dreams ''. The video was filmed on location in New
Zealand in the mountains of Queenstown and on Bethells Beach. During the filming, a severe storm struck, causing trees to fall around them. After evacuating,
filming resumed a week later.
</item 25>

<item 26>
Winhill/Losehill
Winhill/Losehill is a Swedish six-member musical band from Umeå, Sweden led by vocalist Jonas Svennem Lundberg. The band's name is taken from two mountains
located in the English village of Hope, Derbyshire, namely Win Hill and Lose Hill. It is a tribute to the location where Jonas Svennem Lundberg took part in a
folk music camp at a younger age.
</item 26>

<item 27>
My Heart (Lorrie Morgan album)
My Heart is the eighth studio album released by country music artist Lorrie Morgan. It features two chart singles: "Here I Go Again" (#72) and "Maybe Not
Tonight", a duet with Sammy Kershaw (#17). The latter song was also included on Kershaw's 1999 album "Maybe Not Tonight". The track "The Only Thing That Looks
Good on Me Is You" is a cover of a Bryan Adams song.
</item 27>

<item 28>
Mama's Broken Heart
"Mama's Broken Heart" is a song recorded by American country music artist Miranda Lambert. It was released on January 14, 2013 as the fourth single from
Lambert's album, "Four the Record" (2011). "Mama's Broken Heart" was written by Brandy Clark, Shane McAnally and Kacey Musgraves, and is about a woman losing
control after a break-up and ignoring her mother's advice on dealing with such a situation.
</item 28>

<item 29>
Chemical Heart
"Chemical Heart" was the first single released from Grinspoon's third studio album "New Detention" in 2002. It was a surprising change for fans because the
grunge rock band had released ballads before, but they had never released one as their first single, and most people were expecting a hard rocking song like the
later released single "Lost Control". The single marked a change in the band that could be seen after the year-long break they took from touring and recording,
this time working with the record label Sony Universal, a joint venture with Sony BMG and Universal Music Group, instead of their low-key indie label Grudge
Records.
</item 29>

<item 30>
CMT Cross Country
CMT Cross Country is a television show broadcast on Country Music Television and Palladia that pairs two country music artists together. Each episode of CMT
Cross Country features a different set of stars playing together. It is similar in format to "CMT Crossroads", except that in this series, both of the two
artists are predominantly known for their country music contributions, as opposed to "Crossroads", where one of the two artists is from outside the traditional
country genre.
</item 30>

<item 31>
Clashmore
Clashmore (Irish "Clais Mhór") is a village in west County Waterford, Ireland. The village and surrounding district are very low lying, as the name Clais Mór
--- "The great hollow or trench" --- implies; elsewhere the land is rather hilly. It is also a parish in the Roman Catholic Diocese of Waterford and Lismore.
</item 31>

<item 32>
If You See Him/If You See Her
``If You See Him / If You See Her ''is a song written by Terry McBride, Jennifer Kimball and Tommy Lee James, and recorded by American country music artist Reba
McEntire, along with the duo Brooks & Dunn. It served as the title track to each artist's respective 1998 albums (If You See Him for Reba, and If You See Her
for Brooks & Dunn), both released on June 2 of that year. The song was concurrently promoted and distributed by both artists' labels: MCA Nashville and Arista
Nashville, then the respective labels for McEntire and Brooks & Dunn. It is the only single to feature both Kix Brooks & Ronnie Dunn on vocals.
</item 32>

<item 33>
Places in the Heart
Places in the Heart is a 1984 American drama film written and directed by Robert Benton about a U.S. Depression-era Texas widow who tries to save the family
farm with the help of a blind white man and a poor black man. The film stars Sally Field, Lindsay Crouse, Ed Harris, Ray Baker, Amy Madigan, John Malkovich,
Danny Glover, Jerry Haynes and Terry O'Quinn. It was filmed in Waxahachie, Texas on Jack Davis' farm. Field won the Academy Award for Best Actress for her
performance.
</item 33>

<item 34>
Change of Heart (Eric Carmen album)
Change of Heart is a 1978 album by Eric Carmen. It was his third solo LP, and reached #137 on the "Billboard" album chart.
</item 34>

<item 35>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 35>

<item 36>
Love Someone Like Me
"Love Someone Like Me" is a song co-written and recorded by American country music artist Holly Dunn. It was released in May 1987 as the first single from the
album "Cornerstone". The song reached #2 on the "Billboard" Hot Country Singles & Tracks chart. The song was written by Dunn and Radney Foster.
</item 36>

<item 37>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 37>

<item 38>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 38>

<item 39>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 39>

<item 40>
Where the Heart Is (2000 film)
Her estranged mother Mama Lil (Sally Field), visits after seeing her daughter on television, and disappears with the money donated by well - wishers. Sister
Husband arrives and offers to take in Novalee and Americus. Three years later, Novalee becomes a photographer with the help of Moses. When a tornado blows
through Sequoyah, Sister Husband is killed. In her memory, Novalee shoots a picture of Americus and the still - standing buckeye tree amidst the damage from the
storm. After the funeral, Novalee finds out that she is the beneficiary of Sister's estate, totaling around $40,000. Novalee builds a new home for herself and
Americus on Sister's land.
</item 40>

<item 41>
Browns Valley Township, Big Stone County, Minnesota
Browns Valley Township is a township in Big Stone County, Minnesota, United States. The population was 438 as of the 2000 census.
</item 41>

<item 42>
Back to the Future (soundtrack)
``The Washington Post ''- Composed by John Philip Sousa`` Mr. Sandman'' - Performed by The Four Aces ``The Ballad of Davy Crockett ''- Performed by Fess
Parker`` Pledging My Love'' - Performed by Johnny Ace ``Out the Window ''- Performed by Edward Van Halen
</item 42>

<item 43>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 43>

<item 44>
Lancaster Crossing
Lancaster Crossing, also known as Indian Ford, Pecos Crossing, Solomon's Ford, Crossing of the Pecos, Crossing Rio Pecos, Ferry of the Pecos, and Ford Canyon
Crossing, is an historic ford and ferry on the Pecos River, between Crockett County and Pecos County just southeast of Sheffield, Texas. Named after nearby Fort
Lancaster, it is one of the few natural fords on the Pecos River, otherwise known for its steep banks that made crossing difficult.
</item 44>

<item 45>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 45>

<item 46>
I Feel Lucky
"I Feel Lucky" is a song co-written and recorded by American country artist Mary Chapin Carpenter. It was released in May 1992 as the first single from the
album "Come On Come On". The song reached number 4 on the "Billboard" Hot Country Singles & Tracks chart. The Chipettes recorded a cover of this song for the
1992 album "Chipmunks in Low Places". It was written by Carpenter and Don Schlitz.
</item 46>

<item 47>
Pleasant Hill, Nevada County, Arkansas
Pleasant Hill is an unincorporated community in Nevada County, Arkansas, United States. Pleasant Hill is located on Arkansas Highway 19, north-northwest of
Prescott.
</item 47>

<item 48>
Baranya County
The county lies in southern Hungary, on the border with Croatia. The River Drava forms part of its southern border, and the River Danube its eastern border. It
shares borders with the Hungarian counties Somogy, Tolna, and Bács-Kiskun. The capital of Baranya county is Pécs.
</item 48>

<item 49>
Heaven Help the Child
Heaven Help the Child is the 1973 album by country singer-songwriter Mickey Newbury. The album was Newbury's third consecutive release recorded at Cinderella
Studios. Noted for its dramatic remakes of four previous Newbury songs: "Sweet Memories", "Good Morning Dear" from "Harlequin Melodies", "Sunshine" from "Sings
His Own" and "San Francisco Mabel Joy" from "Looks Like Rain", the album is considered equal among Newbury's acclaimed "Looks Like Rain" and "Frisco Mabel Joy".
Apart from its definitive versions of three of Newbury's early songwriting hits, the album is also acclaimed for its title track, with its multi-generational
narrative, the haunting "Cortelia Clark," and the bluegrass classic "Why You Been Gone So Long." In his AllMusic review of the LP, Thom Jurek declares,
"Newbury, for the third time in as many recording sessions, came up with a record that defies categorization. And for the third time in a row, he had done the
impossible, created a masterpiece, a work of perfection."
</item 49>

<item 50>
James Cottriall
James Cottriall (born 1 January 1986, Stratford upon Avon) is an English musician, currently living in Los Angeles, California. He became famous throughout
Austria with the success of his first single, "Unbreakable", which spent twenty weeks in the Austrian top 40 charts in summer 2010. "Unbreakable" was nominated
for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
</item 50>

<item 51>
Where the Heart Is (2000 film)
After... 17 - year - old and seven months pregnant Novalee Nation (Natalie Portman) is abandoned by boyfriend Willy Jack Pickens (Dylan Bruno) at the local
Walmart in Sequoyah when she uses the restroom and buys new shoes, she meets Thelma ``Sister ''Husband (Stockard Channing) who presents her with a buckeye tree,
and Moses Whitecotton (Keith David), a local photographer who advises her to give her baby a strong name. A sickly and homeless Novalee is forced to live in the
Walmart, undetected. Novalee is also acquainted with surly librarian Forney Hull (James Frain) who looks after his alcoholic sister Mary Elizabeth (Margaret
Hoard). During a thunderstorm Novalee, alone at Walmart, goes into labor. Forney, who is now in awe of Novalee, smashes through the Walmart window to help
deliver her child whom she names Americus. Novalee instantly becomes a media darling, and in hospital is befriended by Nurse Lexie Coop (Ashley Judd).
</item 51>

<item 52>
Ore Run
Ore Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson Township.
Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain Formation and the
Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, and the Oquaga association.
</item 52>

<item 53>
Sean Hampton
Born in Ocala, Florida, Hampton is the youngest of five children of a dentist father and a professional model mother. After graduating high school, Hampton
enrolled at Stetson University to pursue a career in law. While in school he not only joined Sigma Nu fraternity (Delta Mu chapter), but caught onto acting.
After college he married his current wife Jennifer and the two moved to Los Angeles where they currently reside.
</item 53>

<item 54>
The Choice (2016 film)
Principal photography on the film began on October 13, 2014, in Wilmington, North Carolina, and lasted through November 21. For the first three days, the crew
and extras filmed at the Dockside Restaurant & Bar and Bridge Tender Marina along with actors, near Wrightsville Beach. On October 20, filming was taking place
at Hanover Seaside Club in Wrightsville Beach. The production later moved to downtown Wilmington, where filming took place in a house.
</item 54>

<item 55>
Back of My Mind
Back of My Mind is the fourth studio album by singer Christopher Cross, released in 1988 through Warner Bros. Records. After both the album and its singles
failed to chart in the United States (although "I Will (Take You Forever)" did chart in several other countries) and due in large part to the general decline in
sales beginning with "Another Page" (1983), Cross was soon released from Warner Bros. "Swept Away" was previously heard on a few episodes of the TV show
"Growing Pains" in 1987. It would be nearly five years until Cross signed a new recording contract with BMG and release a new album, "Rendezvous", in 1993.
</item 55>

<item 56>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 56>

<item 57>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 57>

<item 58>
Here I Am (Patty Loveless song)
"Here I Am" is a song written by Tony Arata, and recorded by American country music artist Patty Loveless. It was released in November 1994 as the second single
from her album "When Fallen Angels Fly". The song reached a number 4 peak in February 1995.
</item 58>

<item 59>
Hunts Run
Hunts Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson
Township. Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain
Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, the Morris
association, and the Oquaga association.
</item 59>

<item 60>
Take Me Home, Country Roads
vinyl releases (A-side) Single by John Denver and Taffy Nivert from the album Poems, Prayers & Promises Released August 1971 Format 7'' vinyl, 12 ''vinyl, maxi,
CD, digital download, cassette single, DataPlay single Recorded 1971 Genre Country Length 3: 08 Label RCA Records Songwriter (s) Bill Danoff, Taffy Nivert, John
Denver Producer (s) Milton Okun, Susan Ruskin John Denver and Taffy Nivert singles chronology`` Friends With You'' (1971) ``Take Me Home, Country Roads
''(1971)`` Everyday'' (1972) ``Friends With You ''(1971)`` Take Me Home, Country Roads'' (1971) ``Everyday ''(1972) Olivia Newton - John singles chronology``
What Is Life'' (1972) What Is Life 1972 ``Take Me Home, Country Roads ''(1973) Take Me Home, Country Roads1973`` Let Me Be There'' (1973) Let Me Be There 1973 B
- side B - side of one of earliest U.S.
</item 60>

<item 61>
Devil Hole Run
Devil Hole Run (also known as Devil's Hole Run) is a tributary of Little Fishing Creek in Columbia County, Pennsylvania, in the United States. It is
approximately long and flows through Pine Township. The stream is mostly surrounded by forested land and it is part of a Locally Significant Area listed on the
Columbia County Natural Areas Inventory. It has a single named tributary. Plantlife common in the vicinity of the stream include hemlock trees. Trout inhabit
the stream itself.
</item 61>

<item 62>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 62>

<item 63>
West Branch Run
West Branch Run (also known as West Branch Little Fishing Creek ) is a tributary of Little Fishing Creek in Lycoming County and Columbia County, in
Pennsylvania, in the United States. It is approximately long and flows through Jordan Township, Lycoming County and . The area of the stream's watershed is .
The stream's only named tributary is Shingle Run. West Branch Run flows through a valley known as California Hollow, which is listed as a "locally significant
site" on the Columbia County Natural Areas Inventory. The Shoemaker Covered Bridge also crosses the stream, as does at least one other bridge in Lycoming
County.
</item 63>

<item 64>
Give My Love to Rose
Give My Love to Rose is a country song by Johnny Cash, which he recorded together with the Tennessee Two at Sun Records under the production of Sam Phillips in
1957. The song was released in August of the same year as the B - side of the single ``Home of the Blues ''(Sun 279), which reached No. 3 in the Country Jockey
charts and No. 5 in the Country & Western Chart.`` Give My Love To Rose'' reached No. 13 in the Country & Western Chart.
</item 64>

<item 65>
New Kid in Town
``New Kid in Town ''is a song by the Eagles from their 1976 studio album Hotel California. It was written by Don Henley, Glenn Frey and J.D. Souther. Released
as the first single from the album, the song became a number - one hit in the US, and number 20 in the UK. The single version has an earlier fade - out than the
album version. The song features Glenn Frey singing the lead vocals, with Don Henley singing main harmony vocals. Randy Meisner plays the guitarrón mexicano,
Don Felder plays electric guitars, and Joe Walsh plays the electric piano and organ parts. The song won the Grammy Award for Best Vocal Arrangement for Two or
More Voices.
</item 65>

<item 66>
Tom Flannery
Tom Flannery (born July 12, 1966) is an American singer-songwriter and playwright from Scranton, Pennsylvania, United States. AllMusic has called him "one of
the most gifted songwriters to emerge at the turn of the century."
</item 66>

<item 67>
Richhill Township, Greene County, Pennsylvania
Richhill Township is a township in Greene County, Pennsylvania, United States. The population was 896 at the 2010 census, down from 1,062 at the 2000 census.
Ryerson Station State Park is a Pennsylvania state park on Duke Lake in the township.
</item 67>

<item 68>
Howard Mill, California
Howard Mill (also, Howard Mill Station) is a former settlement in Lake County, California. It was located southwest of Three Crossing, at an elevation of 3514
feet (1071 m). Howard Mill still appeared on maps as of 1951.
</item 68>

<item 69>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 69>

<item 70>
I Cross My Heart
``I Cross My Heart ''Single by George Strait from the album Pure Country B - side`` You're Right, I'm Wrong'' Released September 28, 1992 Recorded April 16,
1992 Genre Country Length 3: 30 Label MCA Nashville 54478 Songwriter (s) Steve Dorff, Eric Kaz Producer (s) Tony Brown George Strait singles chronology ``So
Much Like My Dad ''(1992)`` I Cross My Heart'' (1992) ``Heartland ''(1993)`` So Much Like My Dad'' (1992) ``I Cross My Heart ''(1992)`` Heartland'' (1993)
</item 70>

<item 71>
Heart Like Mine
"Heart Like Mine" is a song co-written and recorded by American country music artist Miranda Lambert. It was released in January 2011 as the fifth and final
single from her 2009 album "Revolution". Lambert co-wrote this song with Ashley Monroe and Travis Howard.
</item 71>

<item 72>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 72>

<item 73>
My Baby's Got Good Timing
"My Baby's Got Good Timing" is a song co-written and recorded by American country music artist Dan Seals. It was released in October 1984 as the second single
from his album "San Antone". It peaked at #2, thus becoming his first top 5 hit. The song was written by Seals and Bob McDill.
</item 73>

<item 74>
End of the Line (Traveling Wilburys song)
``End of the Line ''is the last track from the Traveling Wilburys' first album, Volume 1, released in 1988. It was also issued as the band's second single, in
January 1989. The song's riding - on - the - rails rhythm suggests its theme and the on - the - move nature of the group. It features all the Wilburys
(excluding Bob Dylan, who was on tour at the time) as lead singers; George Harrison, Jeff Lynne and Roy Orbison sing the choruses in turn, while Tom Petty sings
the verses. The song was mainly written by Harrison and was assigned to his publishing company. In keeping with the collaborative concept behind the Wilburys
project, however, all five members received a songwriting credit.
</item 74>

<item 75>
Douglas Fairbairn
Born Douglas Behl in Elmira, New York, to Jean Melissa "Missy" (née Fairbairn) and Martin E. Behl. His father was born in Westphalen, Germany, and came to
America as a toddler. His mother was born in Huntsville, Ontario, Canada. His parents moved around a lot, married in Cleveland, Ohio in 1918, they lived in
Pennsylvania, New York, and New Jersey. His parents got a divorce when he was a child and he never saw his father again. (His father moved back to New York City
and later died in Santa Barbara, California in 1967.) His mother later remarried, to Wesley Hibbard Bunce, and they moved to Coconut Grove, Florida in 1938.
After going by Douglas Bunce for a time, although not officially, he legally changed his last name to his mother's maiden name in 1955.
</item 75>

<item 76>
True Grit (1969 film)
Frank Ross (John Pickard) is murdered by his hired hand, Tom Chaney (Jeff Corey). Ross's young daughter, Mattie (Kim Darby), travels to Fort Smith, Arkansas,
where she hires aging U.S. Marshal Reuben ``Rooster ''J. Cogburn (John Wayne) to bring Chaney in, raising his fee by shrewdly horse trading with Colonel
Stonehill (Strother Martin). Mattie has heard that Cogburn has`` true grit.'' She gives him a payment to track and capture Chaney, who has taken up with outlaw
``Lucky ''Ned Pepper (Robert Duvall) in Indian Territory (modern - day Oklahoma).
</item 76>

<item 77>
John Breathitt
John Breathitt (September 9, 1786 – February 21, 1834) was the 11th Governor of Kentucky. He was the first Democrat to hold this office and was the second
Kentucky governor to die in office. Shortly after his death, Breathitt County, Kentucky was created and named in his honor.
</item 77>

<item 78>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 78>

<item 79>
Take Me Home, Country Roads
vinyl singles Audio sample file help
</item 79>

<item 80>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 80>

<item 81>
Take Me Home, Country Roads
``Take Me Home, Country Roads ''One of earliest U.S.
</item 81>

<item 82>
Diehls Covered Bridge
The Diehls Covered Bridge, also known as Turner's Bridge, is a historic wooden covered bridge located at Harrison Township in Bedford County, Pennsylvania. It
is a , Burr Truss bridge with a shallow gable roof, constructed in 1892. It crosses the Raystown Branch Juniata River. It is one of 15 historic covered bridges
in Bedford County.
</item 82>

<item 83>
Born in the U.S.A. (song)
``Born in the U.S.A. ''is a 1984 song written and performed by Bruce Springsteen, and released on the album of the same name. One of Springsteen's best - known
singles, Rolling Stone ranked the song 275th on their list of`` The 500 Greatest Songs of All Time'', and in 2001, the RIAA's Songs of the Century placed the
song 59th (out of 365). The song addresses the harmful effects of the Vietnam War on Americans and the treatment of Vietnam veterans upon their return home. It
is an ironic retort to the indifference and hostility with which Vietnam veterans were met.
</item 83>

<item 84>
Crockett County
Crockett County is the name of two counties in the United States, both named for frontiersman and politician Davy Crockett:
</item 84>

<item 85>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 85>

<item 86>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 86>

<item 87>
Little Crooked Run
Little Crooked Run is a tributary of Tomhicken Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North
Union Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. The
main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pottsville Formation and the main soil is the Hazleton soil.
</item 87>

<item 88>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 88>

<item 89>
Casey's Shadow
Casey's Shadow is a 1978 drama Metrocolor film directed by Martin Ritt and starring Walter Matthau. The film was based on a short story in "Ruidoso" (published
April 29,1974, in The New Yorker magazine) by John McPhee. Much of the exterior shots were done in the town of Opelousas, LA (20 miles north of Lafayette, LA).
</item 89>

<item 90>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 90>

<item 91>
Kidnapping of Colleen Stan
In 1996, American rock band Elysian Fields released a song titled ``Jack in the Box ''for their debut studio album, Bleed Your Cedar, which was made available
for purchase that same year. Its lyrical content delves into Stan's experience of being imprisoned by Cameron in the box under the bed he shared with his wife,
and alludes to the power he had over her. The case inspired the name for Richard Ramirez's Texas experimental noise group Black Leather Jesus. In 2012, a short
opera piece composed by Patrik Jarlestam and Jonas Bernander was based on the kidnapping, and premiered in Stockholm, Sweden under the name of Den 4444: e dagen
(The 4444th day). Additionally, the main plot of The Poughkeepsie Tapes (2007) was based on this case. An updated version of Stan's story, Colleen Stan, The
Simple Gifts of Life by Jim Green, was published in 2009. On September 10, 2016, a television movie based on the case titled Girl in the Box premiered on
Lifetime Network; the movie was followed by a two - hour documentary called Colleen Stan: Girl in the Box.
</item 91>

<item 92>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 92>

<item 93>
Hartford Bridge, Cheshire
The Hartford Bridge, or Blue Bridge, is a single-span road bridge crossing the River Weaver at Hartford, Cheshire in England. The bridge is located on the A556
as part of the Northwich bypass.
</item 93>

<item 94>
Adult contemporary music
While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists. Throughout
this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become
successful thanks to a ballad heavy sound. Much as some hot AC and modern rock artists have crossed over into each other, so too has soft AC crossed with
country music in this decade. Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
</item 94>

<item 95>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 95>

<item 96>
Hawk Nelson
Dunn's departure from the band, with Steingard replacing him on vocals marked the shift in the band's genre from fast-paced pop punk to a softer, contemporary
alternative pop rock. On December 11, 2012, Hawk Nelson announced they had signed with Fair Trade Services. "Made" was released on April 2, 2013. The album's
release was preceded by the release of the album's debut single on January 15, 2013, "Words", featuring Bart Millard of MercyMe, which reached No. 1 on the
Christian Hot AC/CHR charts.
</item 96>

<item 97>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 97>

<item 98>
Stoney Creek Township, Henry County, Indiana
Stoney Creek Township is one of thirteen townships in Henry County, Indiana, United States. As of the 2010 census, its population was 817 and it contained 348
housing units.
</item 98>

<item 99>
My Next Broken Heart
"My Next Broken Heart" is a song co-written and recorded by American country music duo Brooks & Dunn. It was released in September 1991 as the second single
from their debut album "Brand New Man". The song was their second straight Number One single on the country charts. It was written by Kix Brooks, Don Cook and
Ronnie Dunn.
</item 99>

<item 100>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 100>
=== END ITEM id=2079d051e2a090ff ===
