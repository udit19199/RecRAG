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

=== ITEM id=f2a52b24a201ef50 ===
Gold sentences and facts:
Sentence 0: In 1980 , The Shining became the basis for a film adaptation directed by Stanley Kubrick . Kubrick 's vision for the movie differed from King 's significantly in many ways , including the portrayal of the Overlook Hotel . The exteriors of Kubrick 's Overlook were supplied by the Timberline Lodge on the slopes of Mt . Hood in Oregon . Inspiration for the interior sets ( erected at Elstree Studios in England ) came from the 1927 Ahwahnee Hotel in Yosemite National Park . The management of the Timberline Lodge , fearful that guests would refuse to stay in their Room 217 if it were featured in a horror movie , insisted that Kubrick change the haunted room in the film to Room 237 .
  Fact 0.0: The Shining became the basis for a film adaptation in 1980.
  Fact 0.1: The Shining film adaptation was directed by Stanley Kubrick.
  Fact 0.2: Kubrick's vision for the movie differed from Stephen King's significantly in many ways.
  Fact 0.3: Kubrick's vision differed from King's in the portrayal of the Overlook Hotel.
  Fact 0.4: The exteriors of Kubrick's Overlook were supplied by the Timberline Lodge.
  Fact 0.5: The Timberline Lodge is on the slopes of Mt. Hood in Oregon.
  Fact 0.6: Inspiration for the interior sets of the Kubrick film came from the 1927 Ahwahnee Hotel in Yosemite National Park.
  Fact 0.7: The interior sets were erected at Elstree Studios in England.
  Fact 0.8: The management of the Timberline Lodge was fearful that guests would refuse to stay in their Room 217 if it were featured in a horror movie.
  Fact 0.9: The management of the Timberline Lodge insisted that Kubrick change the haunted room in the film to Room 237.

Retrieved items:
<item 1>
The Stanley Hotel
Stanley holding one of his violins . The sculpture was installed and dedicated on September 29 , 2016 . They used another hotel to film the outside shots and
the Stanley for inside shots . The Shining ( edit ) Cover of The Shining , first edition , 1977 On October 30 , 1974 , horror writer Stephen King and his wife
Tabitha spent one night at the Stanley Hotel during their one year of residency in Boulder , Colorado . They were driving through Estes Park as night approached
when they happened upon the Stanley Hotel . They decided to book a room and , upon checking in , discovered that they were the only overnight guests . `` They
were just getting ready to close for the season , and we found ourselves the only guests in the place -- with all those long , empty corridors . '' He and his
wife were served dinner in an empty dining room accompanied by canned orchestral music . `` Except for our table all the chairs were up on the tables . So the
music is echoing down the hall , and , I mean , it was like God had put me there to hear that and see those things . ''
</item 1>

<item 2>
The Stanley Hotel
Famous guests ( edit ) The Stanley Hotel has hosted the following persons of note : 1934 - Erich Fromm , the German psychoanalyst 1936 - Gov. Alf Landon ( R ,
Kansas ) : opponent to Franklin Delano Roosevelt 's re-election 1974 - Stephen King , author who was inspired to write The Shining from his stay in room 217
1976 - Bob Dylan & Joan Baez , classic rock icons during the Rolling Thunder Revue tour 1994 - HM Emperor Akihito of Japan with consort and crown prince , on a
state visit to the US Ownership History ( edit ) 1908 - 26 - Freelan Oscar Stanley 1926 - 29 - The Stanley Corporation 1929 - 30 - Freelan Oscar Stanley 1930 -
?
</item 2>

<item 3>
The Stanley Hotel
The buildings were designed by F.O. Stanley with the professional assistance of Denver architect T. Robert Wieger , Henry `` Lord Cornwallis '' Rogers , and
contractor Frank Kirchoff . The site was chosen for its vantage overlooking the Estes valley and Long 's Peak within the National Park . The main building is a
steel - frame structure with wood cladding resting upon a granite masonry foundation . Wood for flooring , clapboarding and finishing was brought from Kirchoff
's Denver Lumberyard and the Bluff City Lumber Company of Pine Bluff , Arkansas . The Griffith sawmill near Bierstadt Lake and Stanley 's own Hidden Valley
lumber operation , located in the future national park , supplied framing material . The materials were brought to Lyons , Colorado by rail and thence to Estes
Park by mule - drawn wagon . Simultaneously , Stanley oversaw the construction of a hydroelectric power plant which brought electricity to Estes Park for the
first time in 1909 . Stanley claimed that his hotel was the first to be powered entirely by electricity from the lighting to the kitchens . Water was supplied
by the Black Canyon Creek which was dammed in 1906 .
</item 3>

<item 4>
The Stanley Hotel
Approximately five miles from the entrance to Rocky Mountain National Park , the Stanley offers panoramic views of Lake Estes , the Rockies and especially Long
's Peak . It was built by Freelan Oscar Stanley of Stanley Steamer fame and opened on July 4 , 1909 , catering to the American upper class at the turn of the
century . The hotel and its surrounding structures are listed on the National Register of Historic Places . The Stanley Hotel hosted the horror novelist Stephen
King , serving as inspiration for the Overlook Hotel in his 1977 bestseller The Shining and its 1980 film adaption of the same name , as well as the location
for the 1997 miniseries . Today , it includes a restaurant , spa , and bed - and - breakfast and provides guided tours which feature the history and alleged
paranormal activity of the site .
</item 4>

<item 5>
The Stanley Hotel
The hedge maze ( edit ) In 2015 , the open area in front of the hotel , originally a driveway for Stanley Steamers and a promenade for guests to enjoy mountain
views , was replaced with a hedge maze . This non-historic feature was added to evoke the hotel 's connection to The Shining . Although a hedge maze features
prominently in Stanley Kubrick 's version of The Shining , no such feature can be found in Stephen King 's novel . The lawn of the Overlook Hotel , as King
imagined it , was adorned with topiary animals and it was set that way for the shooting of the miniseries in 1996 . Historically , neither feature existed at
the Stanley . The design was the result of a competition , chosen from amongst 300 entrants from across the globe . The winning submission was designed by New
York architect Mairim Dallaryan Standing . In 2016 , John Cullen , owner of the Stanley Hotel , announced a competition for a sculpture to be the centerpiece of
the terrace in front of the hotel . Sculptors Sutton Betti and Daniel Glanz won the competition with a sculpture of F.O.
</item 5>

<item 6>
The Stanley Hotel
Main building ( edit ) The floor plan of the main hotel building was laid out to accommodate the various activities popular with the American upper class at the
turn of the twentieth century and the spaces are decorated accordingly . The music room , for instance , with its cream - colored walls ( originally green and
white ) , large windows and fine , classical plaster - work was designed for letter - writing during the day and chamber music at night - cultured pursuits
perceived as feminine . On the other hand , the smoking lounge ( today the Piñon Room ) and adjoining billiard room , with their dark stained - wood elements
and granite fireplace were designated for enjoyment by male guests . Stanley himself , having been raised in a Protestant household in the tee - totaling State
of Maine and having recovered from a serious lung disease , did not smoke cigars or drink alcohol , but these were essential after - dinner activities for most
men at the time . Billiards , however , was among Stanley 's most cherished pastimes . The layout was also determined by air circulation .
</item 6>

<item 7>
The 142-room Stanley Hotel in Estes Park, Colorado, was built by steam-car inventor Freelan Oscar Stanley and opened July 4, 1909, as a luxury resort. Its
Colonial Revival buildings, near Rocky Mountain National Park, are listed on the National Register of Historic Places. Stephen King’s 1974 stay in Room 217
inspired the Overlook Hotel in *The Shining*. The hotel later hosted the 1997 miniseries and now offers lodging, dining,
</item 7>

<item 8>
The Stanley Hotel
The hotel was not equipped with heat until 1983 and closed for the winter every year . The presence of the hotel and Stanley 's own involvement greatly
contributed to the growth of Estes Park ( incorporated in 1917 ) and the creation of the Rocky Mountain National Park ( established in 1915 ) . Stanley operated
the hotel almost as a pastime remarking once that he spent more money than he made each summer . In 1926 , he sold the Stanley to a private company incorporated
for the sole purpose of running it . The venture failed and , in 1929 , Stanley purchased his property out of foreclosure selling it again , in 1930 , to fellow
auto and hotel magnate Roe Emery of Denver . During Emery 's tenure as owner , the structures were painted white inside and out and most of the original electro
- gas fixtures were replaced . Gallery ( edit ) June 2008 February 2011 South elevation Lobby looking east Music Room looking south Architecture ( edit ) The
Stanley Hotel National Register Historic District contains eleven contributing buildings including the main hotel , a concert hall , carriage house and The
Lodge , a smaller bed - and - breakfast originally called Stanley Manor .
</item 8>

<item 9>
The Stanley Hotel
The Stanley Hotel U.S. National Register of Historic Places U.S. Historic district Location 333 Wonderview Avenue , Estes Park , Colorado Coordinates 40 ° 23 ′
0 '' N 105 ° 31 ′ 6 '' W ﻿ / ﻿ 40.38333 ° N 105.51833 ° W ﻿ / 40.38333 ; - 105.51833 Coordinates : 40 ° 23 ′ 0 '' N 105 ° 31 ′ 6 '' W ﻿ / ﻿ 40.38333 ° N
105.51833 ° W ﻿ / 40.38333 ; - 105.51833 Architect Freelan Oscar Stanley , T. Robert Weiger , Henry Rogers Architectural style Colonial Revival NRHP reference #
85001256 Added to NRHP May 26 , 1977 ( Expanded June 20 , 1985 & April 16 , 1998 ) The Stanley Hotel is a 142 - room Colonial Revival hotel in Estes Park ,
Colorado .
</item 9>

<item 10>
The Stanley Hotel
The Stanley hotel - wikipedia The Stanley hotel Jump to : navigation , search `` Stanley Hotel '' redirects here . For the hotel in Nairobi , Kenya , see
Stanley Hotel , Nairobi . The Stanley Hotel U.S. National Register of Historic Places U.S.
</item 10>

<item 11>
The Stanley Hotel
Mile High Cinema . Retrieved 19 February 2013 . Jump up ^ Walker , Chris ( 15 November 2016 ) . `` Stanley Hotel Cancels 2017 Horror Film Fest ; Film Center
Director Resigns '' . Westword . Retrieved 27 March 2017 . Jump up ^ `` Haunted Hotel History '' . www.stanleyhotel.com . Jump up ^ `` Stanley Ghost Stories
Shine with Authenticity '' . www.stanleyhotel.com . Jump up ^ McCarthy , Sky ( 14 April 2016 ) . `` Stanley Hotel guest captures creepy figure in lobby '' . Fox
News . Jump up ^ `` Hotel Tours Estes Park Colorado Tours The Stanley Hotel '' . www.stanleyhotel.com . Jump up ^ `` UPDATED : Haunted Stanley Hotel Suspends
Ghost Hunts '' . Jump up ^ `` The Stanley Hotel : Season 2 , Episode 22 '' . Syfy . Jump up ^ `` Best of the Stanley Hotel : Season 3 , Episode 5 '' . Syfy .
Jump up ^ `` Stanley Hotel - Ghost Adventures - TravelChannel.com '' . Travel Channel .
</item 11>

<item 12>
The Stanley Hotel
Room 217 remains the hotel 's most requested accommodation . Film location and arts venue ( edit ) In 1980 , The Shining became the basis for a film adaptation
directed by Stanley Kubrick . Kubrick 's vision for the movie differed from King 's significantly in many ways , including the portrayal of the Overlook Hotel .
The exteriors of Kubrick 's Overlook were supplied by the Timberline Lodge on the slopes of Mt . Hood in Oregon . Inspiration for the interior sets ( erected at
Elstree Studios in England ) came from the 1927 Ahwahnee Hotel in Yosemite National Park . The management of the Timberline Lodge , fearful that guests would
refuse to stay in their Room 217 if it were featured in a horror movie , insisted that Kubrick change the haunted room in the film to Room 237 . In 1997 The
Shining TV series was produced , with the Stanley Hotel as the primary shooting location . A playhouse version of the main building which adorned the lawn of
the Overlook Hotel in the series can be viewed in the basement of the Stanley .
</item 12>

<item 13>
The Stanley Hotel
New York Times . Retrieved 17 September 2015 . ^ Jump up to : Beahm , George ( September 1998 ) . Stephen King from A to Z : An Encyclopedia of His Life and
Work . Andrews McMeel Publishing . ISBN 9780836269147 . Jump up ^ `` The Stephen King Companion '' Beahm , George Andrews McMeel press 1989 Jump up ^ `` Stephen
King Country '' Beahm , George Running Press 1999 Jump up ^ Vvdailypress.com Archived October 18 , 2006 , at the Wayback Machine . Jump up ^ `` Stephen King :
America 's Best Loved Boogeyman '' Beahm , George Andrews McMeel Press 1998 Jump up ^ `` Stanley Hotel Ghost Story '' . Allstays.com . Retrieved 2007 - 05 - 09
. Jump up ^ McHargue , Brad . `` Inaugural Stanley Film Festival to Showcase Independent Horror Cinema May 2 -- 5 at the Stanley Hotel '' . Mile High Cinema .
Retrieved 19 February 2013 .
</item 13>

<item 14>
The Stanley Hotel
The Hotel has also been used as a filming location for other movies and TV shows ; most notably , as the fictional `` Hotel Danbury '' of Aspen , CO , in the
1994 film Dumb and Dumber . From 2013 to 2015 , the hotel property hosted the Stanley Film Festival , an independent horror film festival operated by the Denver
Film Society , held in early May . The festival featured screenings , panels , student competitions , audience awards and receptions . The Stanley Film Festival
was put on hiatus in 2016 , and canceled for 2017 . The historic Stanley Concert Hall serves as venue for various musical groups such as country - punk band
Murder By Death which has performed a Shining - themed series of concerts in the space . Haunted reputation ( edit ) Despite a peaceful early history , in the
years following the publication of The Shining , The Stanley Hotel has gained a reputation among paranormal investigators for frequent activity . The hotel
offers guided `` Ghost Tours '' to guests and visitors which feature spaces reputed to be exceptionally active . The hotel has also served as a location for
numerous paranormal investigation shows such as Ghost Hunters and Ghost Adventures .
</item 14>

<item 15>
The Stanley Hotel
That night , according to King , `` I dreamed of my three - year - old son running through the corridors , looking back over his shoulder , eyes wide ,
screaming . He was being chased by a fire - hose . I woke up with a tremendous jerk , sweating all over , within an inch of falling out of bed . I got up , lit
a cigarette , sat in a chair looking out the window at the Rockies , and by the time the cigarette was done , I had the bones of The Shining firmly set in my
mind . '' The Shining was published in 1977 and became the third great success of King 's career after Carrie and ' Salem 's Lot . The Overlook Hotel - the
fictional hotel in King 's book inspired by the Stanley - is an evil entity haunted by its many victims . Room 217 of the Overlook features prominently in the
novel , having been the room where King spent the night at the Stanley . This is the room on the second floor in the center of the west wing with a balcony
overlooking the south terrace . Room 217 remains the hotel 's most requested accommodation .
</item 15>

<item 16>
The Stanley Hotel
The stage features a trap door , used for theatrical entrances and exits . The lower level once housed a bowling alley . This feature has long since disappeared
but it possibly resembled the one at the Stanley 's Hunnewell Club in Newton , pictures of which are archived in the Newton Free Library . The hall underwent
extensive repair and renovation in the 2000s . The Lodge ( edit ) Once called Stanley Manor , this smaller hotel between the main structure and the concert hall
is a 2 : 3 scaled - down version of the main hotel . Unlike its model , the manor was fully heated from completion in 1910 which may indicate that Stanley
planned to use it as a winter resort when the main building was closed for the season . However , unlike many other Colorado mountain towns now famous for their
winter sports , Estes Park never attracted off - season visitors in Stanley 's day and the manor remained empty for much of the year . Today it is called The
Lodge and serves as a bed - and - breakfast off - limits to the public .
</item 16>

<item 17>
The Stanley Hotel
The layout was also determined by air circulation . The window at the top of the grand stair provides a pleasant breeze across the lobby , French doors in the
state rooms open onto shaded verandas and the two curving staircases connecting the guest corridors prevent stagnant air in the upper floors . Although the
hotel was finally updated with central heating in 1983 , guests still depend on Rocky Mountain breezes for cooling in the summer . Also completed in 1983 , the
hotel 's service tunnel connects the basement level to the staff entrance . It is cut directly through the granite on which the hotel sits . Concert hall ( edit
) The concert hall , east of the hotel , was built by Stanley in 1909 with the assistance of Henry `` Lord Cornwallis '' Rogers , the same architect who
designed his summer cottage . According to popular legend , it was built as a gift for Flora Stanley who was an avid pianist despite her failing eyesight . The
interior is decorated in the same manner as the smaller music room and somewhat resembles that of the Boston Symphony Hall ( McKim , Mead & White , 1900 ) with
which the Stanleys may have been familiar .
</item 17>

<item 18>
The Stanley Hotel
Contents ( hide ) 1 History 2 Gallery 3 Architecture 3.1 Main Building 3.2 Concert Hall 3.3 The Lodge 3.4 The Hedge Maze 4 The Shining 5 Film location and arts
venue 6 Haunted reputation 7 Famous Guests 8 Ownership History 9 See also 10 References 11 External links History ( edit ) In 1903 , the Yankee steam - powered
car inventor Freelan Oscar Stanley ( 1849 - 1940 ) was stricken with a life - threatening resurgence of tuberculosis . The most highly recommended treatment of
the day was fresh , dry air with lots of sunlight and a hearty diet . Therefore , like many `` lungers '' of his day , Stanley resolved to take the curative air
of Rocky Mountain Colorado . He and Flora arrived in Denver in March and , in June , decided to spend the rest of the summer in the mountains , in Estes Park .
Over the course of the season , Stanley 's health improved dramatically . Impressed by the beauty of the valley and grateful for his recovery , he decided to
return every year .
</item 18>

<item 19>
The Deer Hunter
His direction to his actors : `` You put the gun to your head , Chris , you shoot , you fall over and Bobby cradles your head . '' Filming locations ( edit )
Lemko Hall St. Theodosius Russian Orthodox Cathedral , in the Tremont neighborhood of Cleveland , Ohio . The name plaque is clearly visible in one scene . Lemko
Hall , Cleveland , Ohio . Also located in Tremont , the wedding banquet was filmed here . The name is clearly visible in one scene . U.S. Steel Central Furnaces
in Cleveland , Ohio . Opening sequence steel mill scenes . Patpong , Bangkok , Thailand , the area used to represent Saigon 's red light district . Sai Yok ,
Kanchanaburi Province , Thailand Mount Baker - Snoqualmie National Forest and Nooksack Falls in the North Cascades range of , Washington , deer hunting scenes .
Steubenville , Ohio , for some mill and neighborhood shots . Struthers , Ohio , for external house and long - range road shots .
</item 19>

<item 20>
The Stanley Hotel
- Roe Emery Maurice L. Albertson , Civil Engineer at CSU Maxwell Abbell , Chicago real estate investor 1995 -- present - Grand Heritage Hotel Group See also (
edit ) Freelan Oscar Stanley The Shining ( novel ) The Shining ( film ) The Shining ( miniseries ) Colonial Revival Architecture Estes Park , CO National
Register of Historic Places listings in Larimer County , Colorado References ( edit ) ^ Jump up to : National Park Service ( 2008 - 04 - 15 ) . `` National
Register Information System '' . National Register of Historic Places . National Park Service . ^ Jump up to : `` Rocky Mountain Legends '' .
LegendsOfAmerica.com . Missing or empty url = ( help ) ; access - date = requires url = ( help ) ^ Jump up to : `` Rocky Mountain National Park - Culture '' .
US-Parks.com . Retrieved 2007 - 05 - 10 . Jump up ^ Turkewitz , Julie ( 3 September 2015 ) . `` Hotel That Inspired ' The Shining ' Builds on Its Eerie Appeal
'' . New York Times . Retrieved 17 September 2015 .
</item 20>
=== END ITEM id=f2a52b24a201ef50 ===

=== ITEM id=d767d3eed55a96af ===
Gold sentences and facts:
Sentence 0: Return to Never Land (also known as Peter Pan 2 or Peter Pan In: Return to Never Land) is a 2002 American animated musical fantasy-adventure film produced by Walt Disney Television Animation, and released by Walt Disney Pictures and distributed by Walt Disney Studios Motion Pictures.
  Fact 0.0: Return to Never Land is also known as Peter Pan 2.
  Fact 0.1: Return to Never Land is also known as Peter Pan In: Return to Never Land.
  Fact 0.2: Return to Never Land is a 2002 American film.
  Fact 0.3: Return to Never Land is an animated musical fantasy-adventure film.
  Fact 0.4: Return to Never Land was produced by Walt Disney Television Animation.
  Fact 0.5: Return to Never Land was released by Walt Disney Pictures.
  Fact 0.6: Return to Never Land was distributed by Walt Disney Studios Motion Pictures.
Sentence 1:  The film was co-produced by Walt Disney Pictures and Mayhem Pictures.
  Fact 1.0: Return to Never Land was co-produced by Walt Disney Pictures.
  Fact 1.1: Return to Never Land was co-produced by Mayhem Pictures.

Retrieved items:
<item 1>
Million Dollar Arm
Million Dollar Arm is a 2014 American biographical sports drama film directed by Craig Gillespie and produced by Walt Disney Pictures from a screenplay written
by Thomas McCarthy.

 The film is based on the true story of baseball pitchers Rinku Singh and Dinesh Patel who were discovered by sports agent J. B. Bernstein after winning a
reality show competition.
</item 1>

<item 2>
Josann McGibbon
Josann McGibbon is an American screenwriter working in partnership with Sara Parriott.

 The team's first major success as a screenwriter was the early Brad Pitt film, "The Favor".

 Their biggest hits since then include "Three Men and a Little Lady" and "Runaway Bride".

 In 2007, McGibbon and Parriott co-wrote and produced the hit Debra Messing miniseries, "The Starter Wife".

 "The Starter Wife" received 10 Emmy nominations in 2007, including for best screenwriting, and won one Emmy Award.

 It was also nominated for Golden Globe and Writers Guild awards, and was then produced as a series, also on USA Network.

 McGibbon and Parriott wrote and co-produced the Disney Channel movie, "Descendants" which was directed by Kenny Ortega and premiered in July, 2015.

 On February, 2013, it won the Writers Guild of America Award in television for Outstanding Children's Long Form.

 They then wrote and executive-produced "Descendants 2", also directed by Kenny Ortega, which was simulcast on the Disney Channel, ABC, and the other cable
channels owned by Disney-ABC in July, 2017.
</item 2>

<item 3>
Walt Disney Studios Motion Pictures
Walt Disney Studios Motion Pictures (formerly Buena Vista Pictures Distribution and Buena Vista Film Distribution Company) is an American film distributor owned
by The Walt Disney Company.

 Established in 1953 as Buena Vista Film Distribution Company, the company handles theatrical distribution, marketing and promotion for films produced and
released by the Walt Disney Studios, including Walt Disney Pictures, Walt Disney Animation Studios, Pixar Animation Studios, DisneyToon Studios, Marvel Studios,
Lucasfilm, Disneynature, and Touchstone Pictures.

 The division took on its current name in late 2007, which before that had been Buena Vista Pictures Distribution since 1987.
</item 3>

<item 4>
The Little Mermaid: Ariel's Beginning
The Little Mermaid: Ariel's Beginning (also known as The Little Mermaid III) is a 2008 animated fantasy feature film produced by Walt Disney Pictures and
DisneyToon Studios, and the direct-to-video prequel to Disney's 1989 film "The Little Mermaid".

 Directed by Peggy Holmes, the film's story is set before the events of the 1989 film and the , where all music has been banned from the underwater kingdom of
Atlantica by King Triton, and his youngest daughter Ariel attempts to challenge this law.

 The film features the voices of Jodi Benson, Samuel E. Wright, Sally Field, and Jim Cummings.

 Walt Disney Studios Home Entertainment released the film on August 26, 2008.

 The animated by Toon City Animation, Inc., to Walt Disney Animation Australia by 2008, unit director Pieter Lommerse, workbook supervisor Stephen Lumley,
clean-up director David Hardy, inbetween director Miles Jenkinson, effects director Marvin Petilla, supervising color stylist Jenny North and Aaron Stannard.

 The film contradicts certain events of the television series, implying that it is an independent installment of Disney's "The Little Mermaid" franchise.
</item 4>

<item 5>
Summer Magic
Summer Magic is a 1963 Walt Disney Productions film starring Hayley Mills, Burl Ives, and Dorothy McGuire in a story about a Boston widow and her children
taking up residence in a small town in Maine.

 The film was based on the novel "Mother Carey's Chickens" by Kate Douglas Wiggin and was directed by James Neilson.

 This was the fourth of six film Mills did for Disney, and the young actress received a Golden Globe nomination for her work here.
</item 5>

<item 6>
Never Land Books
The Never Land Books or Never Land Adventures are a series of short chapter books set in Never Land, the home of Peter Pan.

 They are based on the situations and characters established in the novel "Peter and the Starcatchers" and its sequels.

 Like the novels, they are written by Pulitzer Prize-winning humorist Dave Barry and suspense novelist Ridley Pearson, and illustrated by Greg Call.

 Although five books were planned, only three were published, in 2006–2008.

 The stories focus on supporting characters from the novels, such as the Indians, mermaids, pirates, and Lost Boys.

 They include:
</item 6>

<item 7>
John Lasseter
John Alan Lasseter (born January 12, 1957) is an American animator, film director, screenwriter, and film producer.

 He currently is the chief creative officer of Pixar Animation Studios, Walt Disney Animation Studios, and DisneyToon Studios.

 He is also the Principal Creative Advisor for Walt Disney Imagineering.
</item 7>

<item 8>
Disney Renaissance
In the history of The Walt Disney Company, the Disney Renaissance refers to the era from 1989 to 1999 during which Walt Disney Feature Animation (renamed Walt
Disney Animation Studios in 2006) experienced a creative resurgence in producing successful animated films based on well-known stories, which restored public
and critical interest in The Walt Disney Company as a whole.

 During this era, the studio produced and released ten animated films: "The Little Mermaid" (1989), "The Rescuers Down Under" (1990), "Beauty and the Beast"
(1991), "Aladdin" (1992), "The Lion King" (1994), "Pocahontas" (1995), "The Hunchback of Notre Dame" (1996), "Hercules" (1997), "Mulan" (1998) and "Tarzan"
(1999).
</item 8>

<item 9>
Off His Rockers
Off His Rockers is an animated short film produced by Walt Disney Feature Animation and released in 1992.

 It was released theatrically accompanying the film "Honey, I Blew Up the Kid".

 The film started as a side project of director Barry Cook, who, at the time, was working at Walt Disney Feature Animation Florida.

 Starting with a core of six people, the project ended up involving most of the Florida studio's staff of 73 (and some in California), all of whom "donated"
their time to the project beyond their official duties.
</item 9>

<item 10>
Home on the Range (2004 film)
Home on the Range is a 2004 American animated musical western comedy film produced by Walt Disney Feature Animation and released by Walt Disney Pictures.

 The 45th Disney animated feature film, it was the last 2D animated Disney film released until "The Princess and the Frog" in 2009.

 Named after the popular country song of the same name, "Home on the Range" features the voices of Roseanne Barr, Judi Dench, Jennifer Tilly, Cuba Gooding Jr.,
Randy Quaid, and Steve Buscemi.

 The film is set in the Old West, and centers on a mismatched trio of dairy cows—brash, adventurous Maggie; prim, proper Mrs. Caloway; and ditzy, happy-go-lucky
Grace.

 The three cows must capture an infamous cattle rustler named Alameda Slim for his bounty in order to save their idyllic farm from foreclosure.

 Aiding them in their quest is Lucky Jack, a feisty, peg-legged rabbit, but a selfish horse named Buck, eagerly working in the service of Rico, a famous bounty
hunter, seeks the glory for himself.
</item 10>

<item 11>
Peter Pan: Adventures in Never Land
Peter Pan: Adventures in Never Land (also known as Peter Pan in Disney's Return to Never Land) is a 2002 video game based on the Peter Pan Disney franchise.
</item 11>

<item 12>
Scott Free Productions
Scott Free Productions is a British film and television production company founded by filmmakers and brothers Ridley Scott and Tony Scott.

 They formed the feature film development company Percy Main Productions in 1980, naming the company after the English village Percy Main, where their father
grew up.

 The company was renamed to Scott Free Productions in 1995.

 Scott Free has produced films ranging from the 2000 Hollywood blockbuster "Gladiator" (2000) to "smaller pictures" like "Cracks" (2009).

 Between productions of "White Squall" (1996) and "G.I. Jane" (1997), Ridley Scott reorganized the company.
</item 12>

<item 13>
Universal Pictures
Universal Pictures (also referred to as Universal Studios or simply Universal) is an American film studio owned by Comcast through the Universal Filmed
Entertainment Group division of its wholly owned subsidiary NBCUniversal.

 The company was founded in 1912 by Carl Laemmle, Mark Dintenfass, Charles O. Baumann, Adam Kessel, Pat Powers, William Swanson, David Horsley, Robert H.
Cochrane, and Jules Brulatour, and is the oldest surviving film studio in the United States, the world's fourth oldest after Gaumont, Pathé and Nordisk Film,
and the oldest in terms of the overall film market .

 Its studios are located in Universal City, California, and its corporate offices are located in New York City.
</item 13>

<item 14>
Us (film)
Us is a 1991 television movie broadcast on CBS, produced, written and directed by Michael Landon.

 Landon also starred in the film, along with Barney Martin and Casey Peterson.

 It was a pilot for what would have been Landon's fourth consecutive television series; Landon's death that year precluded its going ahead.

 Landon played Jeff Hayes, a man just released from prison after serving many years due to being wrongfully convicted of killing a wealthy man's wife.
</item 14>

<item 15>
Bill Barretta
Barretta also provides additional voices on "Kim Possible".

 His most recent film performance was in Disney's "Muppets Most Wanted", where he also served as a co-producer.

 Barretta also served as an executive producer on the ABC series, "The Muppets".
</item 15>

<item 16>
Walt Disney Pictures
Walt Disney Pictures, Inc. is an American film production company and a subsidiary of Walt Disney Studios, owned by The Walt Disney Company.

 The division is based at the Walt Disney Studios in Burbank, California, and is the main producer of live-action feature films within the Walt Disney Studios
unit.

 It took on its current name in 1983.

 Today, in conjunction with the other units of Walt Disney Studios, Walt Disney Pictures is classified as one of Hollywood's "Big Six" film studios.

 Films produced by Walt Disney Animation Studios and Pixar Animation Studios are also released under this brand.
</item 16>

<item 17>
Return to Never Land
Return to Never Land (also known as Peter Pan 2 or Peter Pan In: Return to Never Land) is a 2002 American animated musical fantasy-adventure film produced by
Walt Disney Television Animation, and released by Walt Disney Pictures and distributed by Walt Disney Studios Motion Pictures.

 The film is a sequel to Walt Disney Feature Animation 1953 film "Peter Pan", It is based on J. M. Barrie's novel "Peter and Wendy", and had a worldwide gross
of $109 million.
</item 17>

<item 18>
Jake and the Never Land Pirates
Jake and the Never Land Pirates (also known as Captain Jake and the Never Land Pirates in the fourth season and associated merchandise) is an Annie
Award-winning musical and interactive American children's animated television series shown on Disney Junior.

 It is based on Disney's "Peter Pan" franchise, which in turn is based on the famous book and play by British author J. M. Barrie.

 It is the first Disney Junior original show following the switch from Playhouse Disney.

 It stars Sean Ryan Fox from "Henry Danger", Megan Richie, Jadon Sand, David Arquette, Corey Burton, Jeff Bennett, Loren Hoskins and Dee Bradley Baker.

 The title character Jake was previously voiced by Colin Ford, and then later by Cameron Boyce, while Izzy was voiced for the first three seasons by Madison
Pettis and Cubby was voiced by Jonathan Morgan Heit.

 The series is created by Disney veteran Bobs Gannaway, whose works include another Disney Junior series, "Mickey Mouse Clubhouse", and films such as "Secret of
the Wings", "The Pirate Fairy" and "".

 The last episode aired on November 6, 2016.
</item 18>

<item 19>
McFarland, USA
McFarland, USA (also known as McFarland) is a 2015 American sports drama film directed by Niki Caro, produced by Mark Ciardi and Gordon Gray, written by
Christopher Cleveland, Bettina Gilois and Grant Thompson with music composed by Antônio Pinto.

 The film was co-produced by Walt Disney Pictures and Mayhem Pictures.

 Based on the true story of a 1987 cross country team from a mainly Latino high school in McFarland, California, the film stars Kevin Costner as Jim White, the
school's coach, who leads the team to win a state championship.

 The film also stars Maria Bello and Morgan Saylor.
</item 19>

<item 20>
Cash McCall
Cash McCall is a 1960 American romantic drama film in Technicolor from Warner Bros., produced by Henry Blanke, directed by Joseph Pevney, that stars James
Garner and Natalie Wood.

 It is based upon the novel of the same name by Cameron Hawley about a man who buys moribund businesses in order to refurbish them and then sell them on at
considerable profit.

 The film's screenplay is by Lenore J. Coffee and Marion Hargrove.
</item 20>
=== END ITEM id=d767d3eed55a96af ===

=== ITEM id=b969edb6107e4338 ===
Gold sentences and facts:
Sentence 0: `` Fore ! '' , originally an Australian interjection , is used to warn anyone standing or moving in the flight of a golf ball . The mention of the term in an 1881 Australian Golf Museum indicates that the term was in use at least as early as that period .
  Fact 0.0: Fore is originally an Australian interjection.
  Fact 0.1: Fore is used to warn anyone standing or moving in the flight of a golf ball.
  Fact 0.2: An 1881 Australian Golf Museum mention of the term exists.
  Fact 0.3: The 1881 mention indicates that the term Fore was in use at least as early as 1881.

Retrieved items:
<item 1>
Gymnosperm
Gymnosperm - wikipedia Gymnosperm Jump to : navigation , search Gymnosperms Temporal range : 370 -- 0 Ma PreЄ Є Pg Devonian - Present Various gymnosperms .
Scientific classification Kingdom : Plantae Subkingdom : Embryophyta ( unranked ) : Gymnospermae ( paraphyletic ) Divisions Pinophyta ( or Coniferophyta ) -
Conifers Ginkgophyta - Ginkgo Cycadophyta - Cycads Gnetophyta - Gnetum , Ephedra , Welwitschia Encephalartos sclavoi cone , about 30 cm long The gymnosperms are
a group of seed - producing plants that includes conifers , cycads , Ginkgo , and gnetophytes . The term `` gymnosperm '' comes from the Greek composite word
γυμνόσπερμος ( γυμνός gymnos , `` naked '' and σπέρμα sperma , `` seed '' ) , meaning `` naked seeds '' .
</item 1>

<item 2>
Orc (Middle-earth)
The original edition of The Hobbit and early drafts of The Lord of the Rings first used goblin everywhere and used hobgoblin for larger , more evil goblins .
While investigating possible sources for the word `` Hobbit '' , Tolkien realised he had made a mistake in using hob - , which is traditionally used to mean a
smaller entity , not a larger one . In later writings , after The Lord of the Rings , ( including The Adventures of Tom Bombadil and many essays published in
The Peoples of Middle - earth ) , Tolkien preferred the spelling Ork , evidently mainly to avoid the form Orcish , which would be naturally pronounced with the
c as / s / instead of / k / in English . Tolkien indeed used the adjective Orkish . According to George MacDonald Fraser in The Light 's on at Signpost ,
Tolkien answered a letter on this subject , confirming that Orcs and goblins were indeed identical . Physical appearance ( edit ) Orcs are described as ugly and
filthy fanged humanoids .
</item 2>

<item 3>
List of narrative techniques
Flashback ( or analeptic reference ) General term for altering time sequences , taking characters back to the beginning of the tale , for instance The story of
`` The Three Apples '' in Arabian Nights tale begins with the discovery of a young woman 's dead body . After the murderer later reveals himself , he narrates
his reasons for the murder as a flashback of events leading up to the discovery of her dead body at the beginning of the story . Flashforward Also called
prolepsis , a scene that temporarily jumps the narrative forward in time . Flashforwards often represent events expected , projected , or imagined to occur in
the future . They may also reveal significant parts of the story that have not yet occurred , but soon will in greater detail . Occurs in A Christmas Carol when
Mr. Scrooge visits the ghost of the future . It is also frequent in the later seasons of the television series Lost . Foreshadowing Implicit yet intentional
efforts of an author to suggest events which have yet to take place in the process of narration .
</item 3>

<item 4>
Stone Age
Consequently , the method is often called `` core - and - flake '' . More recently , the tradition has been called `` small flake '' since the flakes were small
compared to subsequent Acheulean tools . `` The essence of the Oldowan is the making and often immediate use of small flakes . '' Another naming scheme is ``
Pebble Core Technology ( PBC ) '' : `` Pebble cores are ... artifacts that have been shaped by varying amounts of hard - hammer percussion . '' Various
refinements in the shape have been called choppers , discoids , polyhedrons , subspheroid , etc . To date no reasons for the variants have been ascertained : ``
From a functional standpoint , pebble cores seem designed for no specific purpose . '' However , they would not have been manufactured for no purpose : ``
Pebble cores can be useful in many cutting , scraping or chopping tasks , but ... they are not particularly more efficient in such tasks than a sharp - edged
rock ... '' The whole point of their utility is that each is a `` sharp - edged rock '' in locations where nature has not provided any .
</item 4>

<item 5>
Forensic firearm examination
Class characteristics ( edit ) Preliminary examination of the bullet can exclude a large number of weapons by examining the general characteristics of a
recovered bullet . By determining general aspects of the fired ammunition , a number of weapons can be immediately excluded as being incapable of firing that
type of bullet . The make and model of the weapon can also be inferred from the combination of different class characteristics that are common to specific
manufactures . The three main class characteristics of all bullets are the lands and grooves , the caliber of the bullet , and the rifling twist . All three can
be tied directly to the type of barrel that was used to fire the bullet . The lands and grooves of barrel are the bumps and valleys created when the rifling is
created . The caliber is the diameter of the barrel . The twist is the direction of the striations left by the barrel 's rifling , clockwise ( right - handed )
or counterclockwise ( left - handed ) . Most barrels will have a right - handed twist with the exception of weapons created by the Colt 's Manufacturing Company
which uses left - handed twists .
</item 5>

<item 6>
Fore (golf)
These caddies were often warned about oncoming golf balls by a shout of the term `` fore - caddie '' which was eventually shortened to just `` fore ! '' . The
Colonel Bogey March is based on the descending minor third which the original Colonel Bogey whistled instead of yelling Fore around 1914 . Notes ( edit ) Jump
up ^ SND : Fore ^ Jump up to : Why Do Golfers Yell `` Fore '' for Errant Shots ? retrieved June 15 , 2007 Jump up ^ Derivation 4 Fore ! and Caddie retrieved
June 15 , 2007 Jump up ^ The Windsor Magazine : An Illustrated Monthly for Men and Women Vol. 33 , no . 192 ( December 1910 ) References ( edit ) Scott , James
Sibbald David , The British Army : Its Origin , Progress , and Equipment , 1868 Windsor Magazine : An Illustrated Monthly for Men and Women Vol. 32 , no . 292 (
December 1910 ) This golf - related article is a stub . You can help Wikipedia by expanding it .
</item 6>

<item 7>
Forensic firearm examination
1 Magnetic particle inspection 2.2. 2 Chemical restoration 3 Examination of cartridges 4 Examination of bullets 4.1 Class characteristics 4.2 Individual
characteristics 5 Striation databasing 6 Criticisms 7 See also 8 References History ( edit ) The ability to compare ammunition is a direct result of the
invention of rifling around the turn of the 16th century . By forcing the bullet to spin as it travels down the barrel of the weapon the bullet 's accuracy
greatly increases . At the same time , the rifling leaves marks on the bullet that are indicative of that particular barrel . Prior to mass production of
firearms , each barrel and bullet mold was hand made by gunsmiths making them unique . The first successful documented case of forensic firearm examination
occurred in 1835 when a member of the Bow Street Runners in London matched a recovered bullet from a murder victim to a specific mold in a suspect 's home
confirming that he made the bullet . Further evidence that the bullet maker was the perpetrator was found in his home and he was convicted .
</item 7>

<item 8>
Pencil
Consequently , it was called plumbago ( Latin for `` lead ore '' ) . Because the pencil core is still referred to as `` lead '' , or a `` lead '' , many people
have the misconception that the graphite in the pencil is lead , and the black core of pencils is still referred to as lead , even though it never contained the
element lead . The words for pencil in German ( bleistift ) , Irish ( peann luaidhe ) , Arabic ( قلم رصاص qalam raṣāṣ ) , and some other languages literally
mean lead pen . The value of graphite would soon be realised to be enormous , mainly because it could be used to line the moulds for cannonballs ; the mines
were taken over by the Crown and were guarded . When sufficient stores of graphite had been accumulated , the mines were flooded to prevent theft until more was
required . The usefulness of graphite for pencils was discovered as well , but graphite for pencils had to be smuggled . The news of the usefulness of these
early pencils spread far and wide , attracting the attention of artists all over the known world . Because graphite is soft , it requires some form of
encasement .
</item 8>

<item 9>
Fore (golf)
You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Fore_(golf)&oldid=802796028 '' Categories : Golf
terminology Scottish English Golf stubs Hidden categories : All articles with specifically marked weasel - worded phrases Articles with specifically marked
weasel - worded phrases from January 2016 All stub articles Talk About Wikipedia Hrvatski Italiano Norsk Srpskohrvatski / српскохрватски Svenska Edit links This
page was last edited on 28 September 2017 , at 14 : 56 . About Wikipedia
</item 9>

<item 10>
Orc (Middle-earth)
6 A mix of corrupted Elves and Men 7.1. 7 Some cross-bred with Men 8 Individual Orcs 9 Influence on later fantasy 10 Adaptations 11 See also 12 Notes and
references 12.1 Works cited 13 External links Tolkien 's influences ( edit ) See also : Orc Orc is from Old English orcneas , which appears in the epic poem
Beowulf , and refers to one of the races who are called the offspring of Cain during the initial description of Grendel ( `` Þanon untydras ealle onwocon , /
eotenas ond ylfe , ond orcneas '' , ll. 111 -- 112 ) . In a letter of 1954 Tolkien gave orc as `` demon '' and claimed he used the word because of its ``
phonetic suitability '' -- its similarity to various equivalent terms in his Middle - earth languages . In an essay on Elven languages , written in 1954 ,
Tolkien gives meaning of ' orc ' as `` evil spirit or bogey '' and goes on to state that the origin of the Old English word is the Latin name Orcus -- god of
the underworld .
</item 10>

<item 11>
Gymnosperm
The name is based on the unenclosed condition of their seeds ( called ovules in their unfertilized state ) . The non-encased condition of their seeds stands in
contrast to the seeds and ovules of flowering plants ( angiosperms ) , which are enclosed within an ovary . Gymnosperm seeds develop either on the surface of
scales or leaves , which are often modified to form cones , or solitary as in Yew , Torreya , Ginkgo . The gymnosperms and angiosperms together compose the
spermatophytes or seed plants . The gymnosperms are divided into six phyla . Organisms that belong to the Cycadophyta , Ginkgophyta , Gnetophyta , and Pinophyta
( also known as Coniferophyta ) phyla are still in existence while those in the Pteridospermales and Cordaitales phyla are now extinct .
</item 11>

<item 12>
Fore (golf)
Fore ( golf ) - Wikipedia Fore ( golf ) Jump to : navigation , search The tough rubber core of a golf ball makes it a hazard to others following a wayward shot
, despite its weight not exceeding 45.93 g ( 1.62 oz ) `` Fore ! '' , originally an Australian interjection , is used to warn anyone standing or moving in the
flight of a golf ball . The mention of the term in an 1881 Australian Golf Museum indicates that the term was in use at least as early as that period . It is
believed to come from the military `` beware before '' , which an artilleryman about to fire would yell alerting nearby infantrymen to drop to the ground to
avoid the shells overhead . ( Before may mean `` in front of ( the gun being fired ) '' ; fore may mean `` ( look ) ahead '' . ) Other possible origins include
the term being derived from the term `` fore - caddie '' , a caddie waiting down range from the golfer to find where the ball lands .
</item 12>

<item 13>
Melbourne Cup
As a former member of the Victoria Turf Club he conceptually founded the great race with the club committed to offering modest prize - money and a hand beaten
gold watch . The conditions for the race would state `` a sweepstakes of 20 sovereigns '' ( starters ) `` , 10 sovereigns forfeit '' ( acceptance ) `` or 5
sovereigns if declared '' ( nominated ) `` , with 200 sovereigns added money ''. Flemington Racetrack Archived 21 September 2011 at the Wayback Machine . Jump
up ^ `` Archer at Thoroughbred Heritage.com '' . Tbheritage.com . Retrieved 2014 - 02 - 01 . ^ Jump up to : Shoalhaven Hall of Sporting Fame Archived 28 March
2011 at the Wayback Machine . ^ Jump up to : Binney , Keith Robert ( 2005 ) . Horsemen of the First Frontier ( 1788 -- 1900 ) and the Serpent 's Legacy .
Volcanic Productions . p. 367 . ISBN 0 - 646 - 44865 - X .
</item 13>

<item 14>
God Save the Queen
The phrase `` God Save the King '' is much older than the song , appearing , for instance , several times in the King James Bible . A text based on the 1st Book
of Kings Chapter 1 : verses 38 -- 40 , `` ... And all the people rejoic 'd , and said : God save the King ! Long live the King ! May the King live for ever ,
Amen '' , has been sung at every coronation since that of King Edgar in 973 . Scholes says that as early as 1545 `` God Save the King '' was a watchword of the
Royal Navy , with the response being `` Long to reign over us '' . He also notes that the prayer read in churches on anniversaries of the Gunpowder Plot
includes words which might have formed part of the basis for the second verse `` Scatter our enemies ... assuage their malice and confound their devices '' . In
1745 , The Gentleman 's Magazine published `` God save our lord the king : A new song set for two voices '' , describing it `` As sung at both Playhouses '' (
the Theatres Royal at Drury Lane and Covent Garden ) .
</item 14>

<item 15>
Orc (Middle-earth)
About the goblins of The Hobbit , Tolkien wrote : They are not based on direct experience of mine ; but owe , I suppose , a good deal to the goblin tradition
... especially as it appears in George MacDonald , except for the soft feet which I never believed in . Middle - earth terms for Orcs ( edit ) In the High -
elven tongue Quenya , the word for `` Orc '' was urco , plural urqui , meaning `` bogey '' , or `` bogeyman '' , that is , something that provokes fear . In the
Grey - elven tongue Sindarin , it was orch , plural yrch . In the Dwarven tongue Khuzdul , it was rukhs , plural rakhâs . In the language of the Drúedain or
Wild Men , it was gorgûn . In the Black Speech of Mordor , the equivalent was Uruk , as can be seen in Uruk - hai , `` Orc - folk '' . Orc itself is from
Rohirric and the Hobbit - language , which shared linguistic roots , but the term is clearly related to the older Elvish words .
</item 15>

<item 16>
Orc (Middle-earth)
Christopher Tolkien notes that while the author clearly differentiates between `` goblins and Orcs '' in the Tale of Tinúviel , the two terms appear to be
synonymous in the Tale of Turambar . The word Gongs is also used on a few occasions ; it appears both distinct from Orcs and as a sub-type of Orc . Christopher
Tolkien remarks that Gongs are `` evil beings obscurely related to Orcs '' . Both goblins and Orcs are occasionally mentioned as being `` of Melkor '' and also
acting independently . Orcs , goblins , and gongs appear in Tolkien 's two lexicons of elvish languages . The Qenya Lexicon from approximately 1915 defines Orc
as meaning `` monster , demon '' , and the Gnomish Lexicon dated 1917 defines Orc as `` goblin '' and Gong as `` one of a tribe of the Orcs , a goblin '' .
Christopher Tolkien also notes that in the latter lexicon , the word Gnome ( later Noldor ) is an emendation from Goblin .
</item 16>

<item 17>
If a tree falls in a forest
If a tree falls in a forest - wikipedia If a tree falls in a forest Jump to : navigation , search For the 2011 documentary , see If a Tree Falls : A Story of
the Earth Liberation Front . A fallen tree in a forest `` If a tree falls in a forest and no one is around to hear it , does it make a sound ? '' is a
philosophical thought experiment that raises questions regarding observation and perception . Contents ( hide ) 1 History 2 Metaphysics 2.1 The possibility of
unperceived existence 2.2 Knowledge of the unobserved world 2.3 The dissimilarity between sensation and reality 2.4 Buddhist perspectives 2.4. 1 Tibetan 2.4. 2
Zen 2.4. 2.1 Hui - neng 's Flag 2.4.
</item 17>

<item 18>
Forensic firearm examination
Forensic firearm examination - wikipedia Forensic firearm examination Jump to : navigation , search Part of a series on Forensic science Physiological ( show )
Anthropology Biology Bloodstain pattern analysis Botany Dentistry DNA phenotyping DNA profiling Entomology Epidemiology Medicine Palynology Pathology Podiatry
Toxicology Social ( show ) Psychiatry Psychology Psychotherapy Social work Criminalistics ( hide ) Accounting Body identification Chemistry Facial
reconstruction Fingerprint analysis Firearm examination Footwear evidence Forensic arts Profiling Gloveprint analysis Palmprint analysis Questioned document
examination Vein matching Digital forensics ( show ) Computer exams Data analysis Database study Mobile devices Network analysis Photography Video analysis
Audio analysis Related disciplines ( show ) Electrical engineering Engineering Fire investigation Fire accelerant detection Fractography Linguistics Materials
engineering Polymer engineering Statistics Traffic collision reconstruction Related articles ( show ) Crime scene CSI effect Perry Mason syndrome Pollen
calendar Skid mark Trace evidence Use of DNA in forensic entomology Outline Forensic firearm examination is the forensic process of examining the
characteristics of firearms as well as any cartridges or bullets left behind at a crime scene . Specialists in this field are tasked with linking bullets and
cartridges to weapons and weapons to individuals .
</item 18>

<item 19>
Orc (Middle-earth)
They were armed with short broad - bladed swords , not with the curved scimitars usual with Orcs : and they had bows of yew , in length and shape like the bows
of Men . And : Upon a stake in the middle was set a great goblin head ; upon its shattered helm the white badge could still be seen . The `` white badge ''
mentioned in the latter passage makes it clear that the beheaded goblin was one of Saruman 's Uruk - hai . Tolkien writes that these bore a white Elf - rune
with the value of `` S '' on their helmets . Tolkien also wrote the following note , appearing in some editions of The Hobbit : Orc is not an English word . It
occurs in one or two places but is usually translated goblin ( or hobgoblin for the larger kinds ) . Orc is the hobbits ' form of the name given at that time to
these creatures , and it is not connected at all with orc , ork , applied to sea - animals of dolphin - kind .
</item 19>

<item 20>
Forensic firearm examination
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 20>
=== END ITEM id=b969edb6107e4338 ===
