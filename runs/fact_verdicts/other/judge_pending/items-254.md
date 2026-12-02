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

=== ITEM id=f9d2bad3123a99f2 ===
Gold sentences and facts:
Sentence 0: The plot is as follows : Kevin and his family decide to take a trip to Florida , but Kevin takes the wrong plane and ends up in New York City . He tries to make do with what he has , such as using his father 's credit card to stay at the Plaza Hotel , but is soon confronted by the Wet Bandits and must outrun and out - prank them again .
  Fact 0.0: Kevin and his family decide to take a trip to Florida.
  Fact 0.1: Kevin takes the wrong plane.
  Fact 0.2: Kevin ends up in New York City.
  Fact 0.3: Kevin tries to make do with what he has.
  Fact 0.4: Kevin uses his father's credit card to stay at the Plaza Hotel.
  Fact 0.5: Kevin is soon confronted by the Wet Bandits.
  Fact 0.6: Kevin must outrun and out-prank the Wet Bandits again.

Retrieved items:
<item 1>
Home Alone 2: Lost in New York
In the beginning of the novelization , a prologue , which ends up being Marv 's nightmare in prison , he and Harry sneak away from the cops and return to Kevin
's house to seek revenge on Kevin . Kevin bolts into the garage with Marv and Harry in hot pursuit . Harry and Marv end up triggering extra traps that Kevin had
set up in the garage . Kevin watches as Marv ends up triggering a trap where a running lawnmower falls on his head ( This was a trap featured in Home Alone 3 )
. Sequels ( edit ) Main article : Home Alone 3 A second sequel , Home Alone 3 , followed in 1997 . Two additional television movie sequels , Taking Back the
House and The Holiday Heist , would follow in 2002 and 2012 , respectively . See also ( edit ) List of films featuring fictional films References ( edit ) Jump
up ^ `` HOME ALONE 2 - LOST IN NEW YORK ( PG ) '' . British Board of Film Classification . November 4 , 2017 . Retrieved November 10 , 2015 .
</item 1>

<item 2>
Home Alone 2: Lost in New York
All Ye Faithful / O Little Town of Bethlehem / Silent Night Disc Two Christmas Star - Preparing the Trap ( Lyrics by Leslie Bricusse ) ( 4 : 22 ) Another
Christmas in the Trenches ( 2 : 33 ) Running Through Town ( 1 : 16 ) Luring the Thieves * ( 4 : 02 ) Kevin 's Booby Traps ( 7 : 23 ) Down the Rope / Into the
Park ( 5 : 06 ) Reunion at Rockefeller Center / It 's Christmas ( 5 : 21 ) Finale ( 2 : 00 ) We Wish You a Merry Christmas ( Traditional ) and Merry Christmas ,
</item 2>

<item 3>
Diary of a Wimpy Kid: The Getaway
Rodrick then goes back to the teen zone . Greg takes Manny to the Toddler 's Cabana , but Manny gets out of going there because he is not potty trained . He
puts Manny in the pool , but has to get him out again later . Susan booked a charter cruise for the whole family due in thirty minutes . On the cruise ( which
turns out to be a regular boat ) , the captain offers them to go scuba diving . Greg is freaked out by all of the deadly animals , including the venomous box
jellyfish , and only stays in for one photo . As he surfaces , he swallows a big gulp of water . He thinks a seahorse was in there too : so they return to the
resort to see a doctor . Frank and Susan were both seasick , so they just return to the poolside . They see the Director of Fun , who keeps circling their chair
, but suddenly stops at a plastic bag in Manny 's bucket . It is actually a box jellyfish which Manny smuggled from the scuba diving , in which the Director of
Fun launches it back into the pool in fear .
</item 3>

<item 4>
Diary of a Wimpy Kid: The Getaway
They each wear some of the clothes in there ; they first head to the clubhouse , and then the putting green for golf . However , they are spotted by a security
guard , who escorts them out of the green . A family had reported them for wearing their missing clothes . They attempted a failed getaway with a golf cart ,
and are ultimately sent back to the hotel to return the clothes . They were also ejected from the hotel for theft , so they were forced to stay overnight at the
airport hotel . The next day , Susan refuses to leave the resort to leave on a high note . So they sneak in . They skip the pool and then find Rodrick 's
girlfriend with a man named Rodrigo . They go back to the beach , and scavenge for food by distracting others and then eating their food . They go to take one
more photo , but are spotted by the family who they took clothes from . The Heffleys try to escape the resort . Greg heads for the beach and windsurfs away . He
gets stuck in the dolphin swimming area , but is chased back to shore by security .
</item 4>

<item 5>
Home Alone 2: Lost in New York
Mom ( 1983 ) National Lampoon 's Vacation ( 1983 ) Nate and Hayes ( 1983 ) National Lampoon 's European Vacation ( 1985 ) Pretty in Pink ( 1986 ) Some Kind of
Wonderful ( 1987 ) The Great Outdoors ( 1988 ) National Lampoon 's Christmas Vacation ( 1989 ) Home Alone ( 1990 ) Career Opportunities ( 1991 ) Dutch ( 1991 )
Beethoven ( 1992 ) Home Alone 2 : Lost in New York ( 1992 ) Dennis the Menace ( 1993 ) Baby 's Day Out ( 1994 ) Miracle on 34th Street ( 1994 ) 101 Dalmatians (
1996 ) Flubber ( 1997 ) Home Alone 3 ( 1997 ) Reach the Rock ( 1998 ) Just Visiting ( 2001 ) Maid in Manhattan ( 2002 , story ) Drillbit Taylor ( 2008 ,
original character ) Related Do n't You Forget About Me ( 2009 documentary ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 5>

<item 6>
Home Alone 2: Lost in New York
Merry Christmas ( Lyrics by Leslie Bricusse ) ( 2 : 51 ) End Title ( 1 : 32 ) Holiday Flight ( alternate ) ( 2 : 32 ) Suite from `` Angels with Filthy Souls II
'' ( : 56 ) Somewhere in My Memory ( Lyrics by Leslie Bricusse ) ( 3 : 57 ) Star of Bethlehem ( Lyrics by Leslie Bricusse ) ( 3 : 32 ) Christmas Star ( Lyrics
by Leslie Bricusse ) ( 3 : 23 ) Merry Christmas , Merry Christmas ( orchestra ) ( 2 : 23 ) Novelization ( edit ) Home Alone 2 was novelized by Todd Strasser and
published by Scholastic in 1992 to coincide with the film . It has an ISBN of 0 - 590 - 45717 - 9 . An audiobook version was also released read by Tim Curry (
who played the concierge in the film ) . As in the novelization of the first film the McCallisters live in Oak Park , Illinois and the crooks are named as Harry
Lime and Marv Merchants .
</item 6>

<item 7>
Home Alone 2: Lost in New York
While Buzz fakes an apology to Kevin in front of the McCallisters ( who are convinced it is sincere ) , Kevin refuses to apologize to Buzz and storms to the
third floor of the house . Prior to the pageant , Peter has unknowingly caused the alarm clock to reset ; consequently , the family once again oversleeps . In
the confusion they have to rush to reach the airport on time , Kevin falls behind everyone else , and mistakenly boards a flight bound for New York City while
trying to replace the batteries for a Talkboy , carrying Peter 's bag containing his wallet and a large amount of money ; upon arrival in Miami , Kate realizes
that Kevin is missing again . In New York , Kevin tours the city and meets a homeless woman tending to pigeons at Central Park , where he runs off . Kevin goes
to the Plaza Hotel , where he tantalizes the staff into checking in with Peter 's credit card . On Christmas Eve , Kevin tours the city in a limousine and
visits a toy store where he meets its philanthropic owner , Mr. Duncan .
</item 7>

<item 8>
Home Alone 2: Lost in New York
Meanwhile , Kevin goes to his uncle Rob 's townhouse , only to find the house vacant and undergoing renovations , while Rob and his family are in Paris . At
Central Park , he encounters and befriends the pigeon lady . They go to Carnegie Hall , where an orchestra is performing . The pigeon lady explains how her life
collapsed and how she dealt with it by taking care of the pigeons in the park . Kevin gives the pigeon lady some advice and promises that he will be her friend
. Kevin , after remembering what the bandits said , returns to the townhouse , and rigs it with numerous booby traps . Kevin arrives at the toy store during
Harry and Marv 's robbery and throws a brick through the window , setting off the store 's alarm . Kevin then lures the duo to the townhouse , where he springs
the traps and Harry and Marv suffer various injuries . When the duo chase Kevin around the townhouse , he escapes and calls the police .
</item 8>

<item 9>
Home Alone 2: Lost in New York
Disc One Home Alone ( Main Title ) ( 2 : 07 ) This Year 's Wish ( 1 : 47 ) We Overslept Again / Holiday Flight ( 3 : 19 ) Separate Vacations * ( 1 : 58 )
Arrival in New York * * ( 2 : 59 ) The Thieves Return ( 3 : 28 ) Plaza Hotel ( 3 : 04 ) Concierge ( 1 : 31 ) Distant Goodnights ( Christmas Star ) ( Lyrics by
Leslie Bricusse ) ( 2 : 05 ) A Day in the City ( : 59 ) Duncan 's Toy Store ( 2 : 41 ) Turtle Doves ( 1 : 29 ) To the Plaza , Presto ( 3 : 27 ) Race to the Room
/ Hot Pursuit ( 4 : 08 ) Haunted Brownstone ( 3 : 02 ) Appearance of the Pigeon Lady ( 3 : 21 ) Christmas at Carnegie Hall ( 5 : 15 ) O Come ,
</item 9>

<item 10>
Home Alone 2: Lost in New York
Peter suddenly calls out , `` Kevin , you spent $967 on room service ? ! '' at which point Kevin runs off . Cast ( edit ) Main cast ( edit ) Macaulay Culkin as
Kevin McCallister Joe Pesci as Harry Lime Daniel Stern as Marv Merchants The McCallister family ( edit ) Catherine O'Hara as Kate McCallister John Heard as
Peter McCallister Devin Ratray as Buzz McCallister , Kevin 's brother who gets him into trouble Kieran Culkin ( Macaulay Culkin 's younger brother ) as Fuller
McCallister Gerry Bamman as Frank McCallister , Kevin 's uncle Hillary Wolf as Megan McCallister Maureen Elisabeth Shay ( who replaces Angela Goethals ) as
Linnie McCallister Mike Maronna as Jeff McCallister Terrie Snell as Leslie McCallister , Kevin 's aunt Jedidiah Cohen as Rod McCallister Senta Moses as Tracy
McCallister Daiana Campeanu as Sondra McCallister Anna Slotky as Brooke McCallister Other characters ( edit ) Brenda Fricker as the Pigeon Lady Tim Curry as Mr.
</item 10>

<item 11>
Home Alone 2: Lost in New York
Screen Archives . Retrieved October 20 , 2012 . External links ( edit ) Wikiquote has quotations related to : Home Alone 2 : Lost in New York Home Alone 2 :
Lost in New York on IMDb Home Alone 2 : Lost in New York at the TCM Movie Database Home Alone 2 : Lost in New York at AllMovie Home Alone 2 : Lost in New York
at Rotten Tomatoes Movie Locations Guide.com - Maps and directions to Home Alone 2 Filming Locations Home Alone Films Home Alone ( 1990 ) Home Alone 2 : Lost in
New York ( 1992 ) Home Alone 3 ( 1997 ) Home Alone 4 ( 2002 ) Home Alone : The Holiday Heist ( 2012 ) Video games Home Alone ( 1991 ) Home Alone 2 : Lost in New
York ( 1992 ) Home Alone ( 2006 ) Miscellaneous Home Alone : Original Motion Picture Soundtrack Talkboy Chris Columbus Directed Adventures in Babysitting ( 1987
) Heartbreak Hotel ( 1988 ) Home Alone ( 1990 ) Only the Lonely ( 1991 ) Home Alone 2 : Lost in New York ( 1992 ) Mrs.
</item 11>

<item 12>
Home Alone 2: Lost in New York
Hector the concierge Eddie Bracken as Mr. E.F. Duncan Rob Schneider as Cedric the bellhop Dana Ivey as Hester Stone the desk clerk Ralph Foody as Johnny Rip
Taylor , Jaye P. Morgan , and Jimmie Walker as themselves Ally Sheedy as New York ticket agent Chris Columbus as Duncan 's Toy Chest patron Donald Trump as
himself Clare Hoak as Susie Leigh Zimmerman as Fashion Model Steve Sivak as Chours Director Release ( edit ) Marketing ( edit ) Numerous video games based on
Home Alone 2 were released by THQ for such systems as the Sega Genesis , the Nintendo Entertainment System , the Super Nintendo Entertainment System , Game Boy
and personal computers , mostly in late 1992 . A separate hand - held game was released by Tiger Electronics . Numerous board games were also released , some
based around play cards , while another was a close emulation of the classic Mouse Trap . The Talkboy cassette recorder was produced as a tie - in for the movie
by Tiger Electronics ( currently under Hasbro ) based on specifications provided by John Hughes and the movie studio , and sold particularly well after the film
was released on home video .
</item 12>

<item 13>
Home Alone 2: Lost in New York
Contents ( hide ) 1 Plot 2 Cast 2.1 Main cast 2.2 The McCallister family 2.3 Other characters 3 Release 3.1 Marketing 3.2 Box office 3.3 Critical reception 3.4
Home media 3.5 Social Media 4 Music 4.1 Original Score 4.2 Original Soundtrack Album 4.3 The Deluxe Edition 5 Novelization 6 Sequels 7 See also 8 References 9
External links Plot ( edit ) In Chicago , the McCallister family is preparing for a Christmas vacation in Miami . On the night before their departure , the
entire family gathers at Peter and Kate 's home , where their youngest son , Kevin , sees Florida as contradictory to Christmas , on his opinion of the lack of
Christmas trees in Florida . During the school Christmas pageant , Kevin 's older brother Buzz humiliates him during his solo , causing Kevin to retaliate ,
thereby ruining the performance .
</item 13>

<item 14>
Home Alone 2: Lost in New York
It is the second film in the Home Alone series and the sequel to Home Alone . Macaulay Culkin reprises his role as Kevin McCallister , while Joe Pesci and
Daniel Stern reprise their roles as the Wet Bandits , now known as the Sticky Bandits . Catherine O'Hara , John Heard , Rob Schneider , Tim Curry , and Brenda
Fricker are also featured . The plot is as follows : Kevin and his family decide to take a trip to Florida , but Kevin takes the wrong plane and ends up in New
York City . He tries to make do with what he has , such as using his father 's credit card to stay at the Plaza Hotel , but is soon confronted by the Wet
Bandits and must outrun and out - prank them again . The film was shot in Winnetka , Illinois ; O'Hare International Airport in Chicago ; Evanston , Illinois ;
and New York City ( which was star Culkin 's hometown at the time ) . The exterior of Duncan 's Toy Chest in New York City was filmed outside of the Rookery
Building in downtown Chicago .
</item 14>

<item 15>
Diary of a Wimpy Kid: The Getaway
Because the pool workers could n't find the jellyfish , they have to drain the pool . They escape in the commotion , and notice Rodrick is n't there . He had
been left in the sea where they went scuba diving and had extreme sunburn . They return to the suite and decide to spend their last few days outdoors . The next
day , Greg goes to the tennis court in hopes of learning how to play tennis . Unfortunately , it was just a cage full of children with a ball machine and tennis
balls . It turns into a free - for - all , which stops suddenly when a kid recognizes Greg as the family who brought a box jellyfish to the poolside . He tries
to tell them that it was Manny 's fault , but they throw tennis balls at him . He quickly escapes the cage and goes back to the suite with his family . They
were out of things to do and want to leave the resort early ; however , Frank refuses to leave until he gets a decent meal . Manny discovers that the suitcase
they got on mistake fell and broke and also has the clothes they need to get in the clubhouse .
</item 15>

<item 16>
Home Alone 2: Lost in New York
American Airlines again had product placement in the film with the McCallisters making their trip on the airline 's two Boeing 767 - 200s . In the first film ,
a McDonnell Douglas DC - 10 was used . For the release of the first two films on home video , the airline became a sponsor. . Coca - Cola products make several
appearances in the film , including in scenes when Kevin rides a limousine and when Kevin 's cousin Fuller wakes up at the Plaza Hotel . Notably , Pepsi
products appeared in the first Home Alone film instead . Box office ( edit ) Home Alone 2 opened to $31.1 million from 2,222 theaters , averaging $14,008 per
site . While it started off better than Home Alone , the final box office gross was much less . $173.6 million was taken in the United States and a total of
$359 million worldwide . The film was released in the United Kingdom on December 11 , 1992 , and topped the country 's box office that weekend .
</item 16>

<item 17>
Home Alone 2: Lost in New York
Duncan . Kevin learns that the proceeds from the store 's Christmas sales will be donated to a children 's hospital . Kevin donates $20 to the hospital . As a
token of appreciation , Mr. Duncan offers Kevin a pair of ceramic turtledoves as a gift , instructing him to give one to another person as a sign of eternal
friendship . After running into Harry and Marv , who have recently escaped from prison and are now called `` The Sticky Bandits '' , Kevin retreats to the Plaza
Hotel . The hotel 's concierge , Mr. Hector , confronts Kevin about the credit card , which has been reported stolen . Kevin flees after evading Mr. Hector ,
but is captured by Harry and Marv . The duo discuss plans for breaking into the toy store that night . Kevin manages to escape by pinching a woman in front of
him , which results in the woman attacking the duo . Kevin 's family travels to New York after tracking the whereabouts of the stolen credit card , and Kate
searches the city for Kevin .
</item 17>

<item 18>
Diary of a Wimpy Kid: The Getaway
They first try the banana boat , but this is ruined when a kid using a water trampoline lands on and bursts their float . They get hungry , so they go to the
golf clubhouse which turns them down as they are not following the dress code . They go to the swim - up bar , and learn of a monkey which has been returning
there for drinks every day . They are chased away when Manny finds the TV remote , changes the channel to his favorite cartoons , and throws the remote in the
water . Greg goes to the arcade , and the family regroup later to find Rodrick . The same girl he helped earlier is now his girlfriend . In the evening , they
go to the beach bonfire and go to see turtles hatching . Just as they are prepared to leave , they begin to hatch , but they lose their way to the sea as people
are using the flashes on their phones to take photos . The next day , Susan goes to the spa and Frank goes to the gym . Rodrick then goes back to the teen zone
.
</item 18>

<item 19>
Diary of a Wimpy Kid: The Getaway
He is even excited by the activities the resort offer which he sees on the bus . However , Frank and Susan are disappointed that the resort has since changed ,
and it is now split with a family side ( the Mild Side ) and a couple side ( the Wild Side ) . The family also discovers that they got the wrong luggage that is
locked , and their luggage was sent back home . They only have the clothes they put in their carry on luggage . They attempt to buy some new clothes , but Frank
wo n't buy them as they are too expensive . The family goes to explore the resort and end up at the pool . The Director of Fun shows up , however , and gets
everybody moving . Greg is forced to take part in two games . After this , Greg sees an iguana by the pool and is worried , so the family goes to get some lunch
. Greg and his family try to eat outside ; however , too many birds and bugs keep ruining their meals . Frank contracts a stomach bug from his water , so they
head back to the suite . The next day , Greg uses the shower which is outside .
</item 19>

<item 20>
Home Alone 2: Lost in New York
When the duo chase Kevin around the townhouse , he escapes and calls the police . Harry and Marv catch him and take him down to Central Park to kill him , but
the pigeon lady sneaks in and throws birdseed on the duo , and the pigeons storm in to incapacitate them . Kevin sets off fireworks he had bought earlier to
signal the police . The police arrive and arrest the bandits . At the toy store , Mr. Duncan finds a note from Kevin attached to the brick , explaining about
what happened . Kate , still searching for Kevin on foot , remembers his fondness for Christmas trees . After observing Kevin making a wish at the Rockefeller
Center Christmas Tree , Kate meets him there , and they reconcile . On Christmas Day , a truckload of gifts arrive at the McCallisters ' hotel room from the toy
store . Kevin and Buzz reconcile , and Buzz allows him to open up the first present . Kevin goes to Central Park to give the pigeon lady the second turtledove .
At the Plaza , Buzz receives the bill for Kevin 's stay from Cedric and shows it to Peter .
</item 20>
=== END ITEM id=f9d2bad3123a99f2 ===

=== ITEM id=59285e2f5a19376f ===
Gold sentences and facts:
Sentence 0:  It is a companion book to "A Wrinkle in Time", and part of the Time Quintet.
  Fact 0.0: The book is a companion book to 'A Wrinkle in Time'.
  Fact 0.1: The book is part of the Time Quintet.
Sentence 1: The Time Quintet is a fantasy/science fiction series of five young adult novels written by Madeleine L'Engle.
  Fact 1.0: The Time Quintet is a fantasy/science fiction series.
  Fact 1.1: The Time Quintet is a series of five young adult novels.
  Fact 1.2: The Time Quintet was written by Madeleine L'Engle.

Retrieved items:
<item 1>
The Frost King
"The Frost King" was a short story about King Jack Frost written by 11-year-old Helen Keller.

 Keller's teacher, Anne Sullivan, had mentioned that the autumn leaves were "painted ruby, emerald, gold, crimson, and brown," and Keller, by her own account,
imagined fairies doing the work.

 Keller wrote a story about how a cask of jewels, being transported by fairy servants, had melted in the sun and covered the leaves.

 As a birthday gift, Keller sent the story to Michael Anagnos, head of the Perkins School for the Blind, who published the story in "The Mentor," the Perkins
alumni magazine.

 It was picked up by "The Goodson Gazette", a journal on deaf-blind education, based in Virginia.
</item 1>

<item 2>
Wizards (Asimov anthology)
Wizards is an anthology of themed fantasy and science fiction short stories on the subject of wizards edited by Isaac Asimov, Martin H. Greenberg and Charles G.
Waugh.

 The first volume in their Isaac Asimov's Magical Worlds of Fantasy series, it was first published in paperback by Signet/New American Library in October 1983.

 It was later gathered together with "Witches", the second book in the series, into the omnibus hardcover collection "Isaac Asimov's Magical Worlds of Fantasy:
Witches & Wizards" (1985).
</item 2>

<item 3>
The Bone Forest
The Bone Forest is a collection of fantasy short stories by British writer Robert Holdstock, published in 1991 (UK) and 1992 (US).

 It opens with a novella of the same name, followed by seven short stories.

 The novella is a prequel to the entire "Mythago Wood" cycle.

 According to the author it was written "to fill in the background and back-story to "Mythago Wood"" at the request of a screenwriter who was working on a
planned movie version of "Mythago Wood."
</item 3>

<item 4>
Horizon (novel)
Horizon is a fantasy novel by American writer Lois McMaster Bujold.

 It is the fourth in the tetralogy "The Sharing Knife".
</item 4>

<item 5>
John Howard (author)
John Howard is an English author, born in London in 1961.

 His fiction has appeared in anthologies, magazines, and the collections "The Silver Voices", "Written by Daylight", and "Cities and Thrones and Powers".

 The majority of Howard's stories have central and eastern European settings; many are set in the fictional Romanian town of Steaua de Munte.

 "The Defeat of Grief" is a novella set in Steaua de Munte and the real Black Sea resort of Balcic; the novellas "The Fatal Vision" (in "Cities and Thrones and
Powers") and "The Lustre of Time" form part of an ongoing series with Steaua de Munte architect and academic Cristian Luca as protagonist.

 "Numbered as Sand or the Stars" attempts a 'secret history' of Hungary between the World Wars.
</item 5>

<item 6>
Deceit (Doctor Who novel)
Deceit is an original novel written by Peter Darvill-Evans and based on the long-running British science fiction television series "Doctor Who".

 It features the Seventh Doctor, Ace and Bernice.

 Also included is "Doctor Who Magazine" comic character Abslom Daak, in his first appearance outside "DWM".

 A prelude to the novel, also penned by Darvill-Evans, appeared in "Doctor Who Magazine" #198.
</item 6>

<item 7>
Warlord of the Air
The Warlord of the Air is a 1971 British alternate history science fiction novel written by Michael Moorcock.

 It concerns the adventures of Oswald Bastable, an Edwardian era soldier stationed in India, and his adventures in an alternate universe, in his own future,
wherein the First World War never happened.

 It is the first part of Moorcock's 'A Nomad of the Time Streams' trilogy and, in its use of speculative technology (such as airships) juxtaposed against an
Edwardian setting, it is widely considered to be one of the first steampunk novels.

 The novel was first published by Ace Books as part of their Ace Science Fiction Specials series.
</item 7>

<item 8>
Stephen R. Donaldson
Stephen Reeder Donaldson (born May 13, 1947) is an American fantasy, science fiction and mystery novelist, most famous for "The Chronicles of Thomas Covenant",
his ten-novel fantasy series.

 His work is characterized by psychological complexity, conceptual abstractness, moral bleakness, and the use of an arcane vocabulary, and has attracted
critical praise for its "imagination, vivid characterizations, and fast pace".

 He earned his bachelor's degree from The College of Wooster and a Master's degree from Kent State University.

 He currently resides in New Mexico.
</item 8>

<item 9>
The Happy Journey to Trenton and Camden
The Happy Journey to Trenton and Camden is a one act play by American novelist and playwright Thornton Wilder written in 1931.

 It was first published in "The Long Christmas Dinner and Other Plays in One Act" (New York: Coward-McCann, 1931).
</item 9>

<item 10>
Dust in the Wind (film)
Dust in the Wind is a 1986 film by Taiwanese filmmaker Hou Hsiao-hsien.

 It is based on co-screenwriter Wu Nien-jen's own experiences, and is the final part of Hou's coming-of-age trilogy, with the others being "A Summer at
Grandpa's" (1984) and "The Time to Live and the Time to Die" (1985).
</item 10>

<item 11>
The Four Winds of Love
The Four Winds of Love is the overall title for a series of six novels written by Compton Mackenzie, "The East Wind of Love" (1937), "The South Wind of Love"
(1938), "The West Wind of Love" (1940), "West to North" (1942), "The North Wind of Love, Book 1" (1944) and "The North Wind of Love, Book 2" (1945), which taken
together constitute a major fictional chronicle of the first forty years of the twentieth century.

 The main protagonist of the hexalogy is the semi-autobiographical character of John Ogilvie.
</item 11>

<item 12>
Gate of Ivory, Gate of Horn
Gate of Ivory, Gate of Horn is a fantasy novel by British author Robert Holdstock.

 It was originally published in the United States in 1997 (and in the United Kingdom under the title "Gate of Ivory" in 1998.)

 The story is a prequel to "Mythago Wood" and explores Christian Huxley's quest into Ryhope Wood and the apparent suicide of his mother, Jennifer Huxley.

 The title of the book refers to the gates of horn and ivory described in both Homer's "Odyssey" and Virgil's "Aeneid".
</item 12>

<item 13>
Time Quintet
The Time Quintet is a fantasy/science fiction series of five young adult novels written by Madeleine L'Engle.
</item 13>

<item 14>
Kim Edwards
Kim Edwards (born May 4, 1958) is an American author and educator.

 She was born in Killeen, Texas, grew up in the Finger Lakes region of upstate New York, and graduated from Colgate University and The University of Iowa, where
she earned an MFA in fiction and an MA in linguistics.

 She is the author of a story collection, "The Secrets of a Fire King", which was a finalist for the PEN/Hemingway Award; her stories have been published in
"The Paris Review, Story, Ploughshares, Zoetrope", and many other periodicals.

 She has received many awards for the short story as well, including a Pushcart Prize, the National Magazine Award, the Nelson Algren Award, and inclusion in
both "The Best American Short Stories" and the Symphony Space program ‘Selected Shorts.’

 She is the recipient of a Whiting Writers’ Award, as well as grants from the Pennsylvania and Kentucky Arts Councils, the Kentucky Foundation for Women, and
the National Endowment for the Arts.
</item 14>

<item 15>
First North Americans
First North Americans are a series of historical fiction novels published by Tor and written by husband and wife co-authors W. Michael Gear & Kathleen O'Neal
Gear.

 The series, which began with 1990's "People of the Wolf", explores various civilizations and cultures in prehistoric North America.

 It is comparable to Jean M. Auel's "Earth's Children" series, set in prehistoric Europe, but each of its books focuses on a different time period, location,
and set of characters.

 The first four novels form a coherent, more or less linear narrative, from the initial migration of Siberian peoples into what is now Canada and Alaska (People
of the Wolf) through the florescence of the Mississippian semi-urban mound-building culture, considered the "high-water mark" of North American pre-Columbian
civilization, around 1000 AD.

 The remaining novels cover a wide variety of times and settings, in no particular order, ranging from tropical Florida in the 6th millennium BC to the Chaco
Empire of the Southwest in the 13th century AD.
</item 15>

<item 16>
Uncle Wiggily
Uncle Wiggily Longears is the main character of a series of children's stories by American author Howard R. Garis.

 He began writing the stories for the "Newark News" in 1910.

 Garis penned an Uncle Wiggily story every day (except Sundays) for more than 30 years, and published 79 books within the author's lifetime.

 According to his obituary in the "Chicago Tribune", a walk in the woods in Verona, New Jersey was his inspiration.

 The books featured work by several illustrators, notably Lansing Campbell.

 Other illustrators of the series included George L. Carlson, Louis Wisa, Elmer Rache, Edward Bloomfield, Lang Campbell and Mary and Wallace Stover.
</item 16>

<item 17>
A Wind in the Door
A Wind in the Door is a young adult science fantasy novel by Madeleine L'Engle.

 It is a companion book to "A Wrinkle in Time", and part of the Time Quintet.
</item 17>

<item 18>
Never Land Books
The Never Land Books or Never Land Adventures are a series of short chapter books set in Never Land, the home of Peter Pan.

 They are based on the situations and characters established in the novel "Peter and the Starcatchers" and its sequels.

 Like the novels, they are written by Pulitzer Prize-winning humorist Dave Barry and suspense novelist Ridley Pearson, and illustrated by Greg Call.

 Although five books were planned, only three were published, in 2006–2008.

 The stories focus on supporting characters from the novels, such as the Indians, mermaids, pirates, and Lost Boys.

 They include:
</item 18>

<item 19>
Edgar Allan Poe’s humorous “A Predicament,” originally “The Scythe of Time,” parodies Gothic sensation tales and is often paired with “How to Write a Blackwood
Article.” British writer Michael Moorcock (born 1939), famed for Elric, wrote the science-fiction novels *Behold the Man* (expanded from a 1966 novella; title
from John’s Gospel), *The Final Programme*, *The Warlord of the Air* (1971; an
</item 19>

<item 20>
Wild Fire (novel)
Wild Fire is a 2006 novel by American author, Nelson DeMille.

 It is the fourth of DeMille's novels to feature Detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New York
City.

 The novel is the sequel to Night Fall and takes place approximately one year later.

 Wild Fire is followed by DeMille’s 2010 novel, The Lion.
</item 20>
=== END ITEM id=59285e2f5a19376f ===

=== ITEM id=548274c7843b8438 ===
Gold sentences and facts:
Sentence 0: The season is scheduled to be released on March 8 , 2018 .
  Fact 0.0: The season is scheduled to be released on March 8, 2018.

Retrieved items:
<item 1>
Jessica Jones (season 2)
Entertainment Weekly . Archived from the original on December 28 , 2017 . Retrieved December 28 , 2017 . Jump up ^ Bentley , Jean ( January 18 , 2016 ) . `` Do
Jessica Jones and Luke Cage Have a Future ? Krysten Ritter Hopes So '' . E !. Archived from the original on January 18 , 2016 . Retrieved January 18 , 2016 . ^
Jump up to : Abrams , Natalie ( August 12 , 2016 ) . `` Jessica Jones boss teases Jessica - Trish dynamic in season 2 '' . Entertainment Weekly . Archived from
the original on August 13 , 2016 . Retrieved August 13 , 2016 . Jump up ^ Patten , Dominic ( November 18 , 2015 ) . `` ' Marvel 's Jessica Jones ' EP Melissa
Rosenberg On Luke Cage , Season 2 , ' Supergirl ' & Gender Parity In Hollywood '' . Deadline.com . Archived from the original on November 19 , 2015 .
</item 1>

<item 2>
Jessica Jones (season 2)
People do n't just heal '' . She added that Jones ' killing of Kilgrave at the end of the first season was `` a life changing experience '' and something that
would affect the character going forward . Rosenberg also stated that the season would be `` about digging deeper into this chaos and peeling back those layers
( of Jones ' life ) , just going to the core of her being '' after the first season focused on Jones ' trauma and facing her abuser . Casting ( edit ) After the
season was ordered , several main cast members revealed that they would return for the second season , including Ritter as Jessica Jones , Rachael Taylor as
Patricia `` Trish '' Walker , and Carrie - Anne Moss as Jeri Hogarth . Eka Darville also reprises his role as Malcolm Ducasse . In March 2017 , J.R. Ramirez was
cast as Oscar , which was revealed in July after the airing of his character 's death on Power . By that month , Leah Gibson had also joined the cast , in the
role of Ingrid .
</item 2>

<item 3>
Jessica Jones (season 2)
This was a goal that `` Marvel was completely on board with '' , and given the demand of many talented female directors at the time , the series ' producers
looked to book only female directors first , and approach male directors later in the pre-production phase if needed . Another member of the production
suggested that the series book only female directors for the season , which Rosenberg `` had n't contemplated ( as a ) concept prior to that conversation '' .
She quickly made that the goal of the production , and in October 2016 , Rosenberg confirmed that all 13 episodes of the season would be directed by women .
Release ( edit ) The second season of Jessica Jones is scheduled to be released on March 8 , 2018 , on the streaming service Netflix worldwide , in Ultra HD 4K
and high dynamic range . Marketing ( edit ) In December 2017 , a teaser trailer for the season was released , along with announcing the season release date .
References ( edit ) ^ Jump up to : Arrant , Chris ( January 17 , 2016 ) . `` JESSICA JONES Renewed For Second Season '' . Newsarama .
</item 3>

<item 4>
Jessica Jones (season 2)
As Kilgrave does appear in the season , Rosenberg felt it was important to have him return to `` be that mirror again '' for Jones , as he is `` such a part of
her construction and her dilemma '' . Rosenberg also hoped to `` further expand on the ensemble and on Jessica 's world '' by giving more screen time to
supporting characters , noting that in the first season , `` the trick of a show that 's called Jessica Jones ( is if ) she 's not in the scene , it 's not a
guarantee that scene will end up in the final picture . You have to earn secondary character stories . You have to flesh them out enough so that they can
eventually carry stories of their own '' in future seasons . She also wanted to continue to explore the relationship between Jones and Trish Walker , stating ``
That is the core relationship in the piece . It is about female friendship , it is about how friends evolve -- they 're sisters , really -- and it 's about how
they evolve and ping off each other . ''
</item 4>

<item 5>
Jessica Jones (season 2)
Jump up ^ Arrant , Christ ( April 6 , 2017 ) . `` Maleficent Actor Cast As ' Undisclosed Character ' For Jessica Jones ' 2nd Season '' . Newsarama . Archived
from the original on April 8 , 2017 . Retrieved April 8 , 2017 . Jump up ^ Hood , Cooper ( March 19 , 2017 ) . `` The Defenders Has Finished Filming '' . Screen
Rant . Archived from the original on March 20 , 2017 . Retrieved March 19 , 2017 . Jump up ^ Russell , Scarlett ( May 11 , 2016 ) . `` Defenders and Jessica
Jones season 2 will be filmed back to back , says Krysten Ritter '' . Digital Spy . Archived from the original on May 12 , 2016 . Retrieved May 12 , 2016 . Jump
up ^ Zegers , Kelly ( June 6 , 2017 ) . `` Netflix hit ' Jessica Jones ' films at Long Island Aquarium '' . Northforker .
</item 5>

<item 6>
Jessica Jones (season 2)
`` ' Jessica Jones ' : Raelle Tucker Joins Netflix Series As Executive Producer '' . Deadline.com . Archived from the original on April 1 , 2016 . Retrieved
March 31 , 2016 . ^ Jump up to : Dibdin , Emma ( September 20 , 2016 ) . `` What To Expect From the Second Season of Jessica Jones '' . Esquire . Archived from
the original on September 20 , 2016 . Retrieved September 20 , 2016 . ^ Jump up to : Ryan , Maureen ( October 22 , 2016 ) . `` ' Jessica Jones ' Hires All Women
Directors for Season 2 , Showrunner Says '' . Variety . Archived from the original on October 23 , 2016 . Retrieved October 23 , 2016 . ^ Jump up to : Schwartz
, Terri ( August 9 , 2016 ) . `` Jessica Jones Showrunner Melissa Rosenberg Previews The Defenders Aftermath And Season 2 Plans '' . IGN . Archived from the
original on August 10 , 2016 .
</item 6>

<item 7>
Jessica Jones (season 2)
Jessica Jones ( season 2 ) - wikipedia Jessica Jones ( season 2 ) Jump to : navigation , search Jessica Jones ( season 2 ) Promotional poster Starring Krysten
Ritter Rachael Taylor Carrie - Anne Moss Eka Darville Leah Gibson J.R. Ramirez Country of origin United States Release Original network Netflix Season
chronology ← Previous Season 1 List of Jessica Jones episodes The second season of the American web television series Jessica Jones , which is based on the
Marvel Comics character of the same name , follows Jones as she takes on a new case after the events surrounding her encounter with Kilgrave . It is set in the
Marvel Cinematic Universe ( MCU ) , sharing continuity with the films and other television series of the franchise . The season will be produced by Marvel
Television in association with ABC Studios and Tall Girls Productions , with Melissa Rosenberg serving as showrunner . Krysten Ritter stars as Jones , with
Rachael Taylor , Carrie - Anne Moss , and Eka Darville also returning from the first season . They are joined by Leah Gibson and J.R. Ramirez .
</item 7>

<item 8>
Jessica Jones (season 2)
`` Netflix hit ' Jessica Jones ' films at Long Island Aquarium '' . Northforker . Archived from the original on June 12 , 2017 . Retrieved June 12 , 2017 . Jump
up ^ Ridgely , Charlie ( September 15 , 2017 ) . `` Filming Wraps on ' Jessica Jones ' Season 2 '' . Comicbook.com . Archived from the original on September 15
, 2017 . Retrieved September 15 , 2017 . ^ Jump up to : Ramos , Dino - Ray ( December 9 , 2017 ) . `` ' Marvel 's Jessica Jones ' : Season 2 Premiere Date Set
For Netflix Superhero Series '' . Deadline.com . Archived from the original on December 10 , 2017 . Retrieved December 10 , 2017 . Jump up ^ `` Marvel 's
Jessica Jones '' . Netflix . Archived from the original on September 7 , 2016 . Retrieved September 7 , 2016 .
</item 8>

<item 9>
Jessica Jones (season 2)
Retrieved September 7 , 2016 . External links ( edit ) Marvel 's Jessica Jones on IMDb Marvel 's Jessica Jones at TV.com Jessica Jones Brian Michael Bendis
Michael Gaydos Supporting characters Luke Cage Carol Danvers Jessica Drew Ben Urich Enemies Man Mountain Marko Purple Man Publications Alias The Pulse Jessica
Jones In other media Jessica Jones season 1 characters Related articles Daily Bugle New Avengers Marvel Cinematic Universe Feature films Phase One Iron Man The
Incredible Hulk Iron Man 2 Thor Captain America : The First Avenger The Avengers accolades Phase Two Iron Man 3 Thor : The Dark World Captain America : The
Winter Soldier Guardians of the Galaxy Avengers : Age of Ultron Ant - Man Phase Three Captain America : Civil War Doctor Strange Guardians of the Galaxy Vol. 2
Spider - Man : Homecoming Thor : Ragnarok Black Panther Avengers : Infinity War production Ant - Man and the Wasp Untitled Avengers film production Television
series ABC Agents of S.H.I.E.L.D.
</item 9>

<item 10>
Jessica Jones (season 2)
They are joined by Leah Gibson and J.R. Ramirez . The second season was ordered in January 2016 , with filming beginning in April 2017 , back - to - back with
the miniseries Marvel 's The Defenders . Filming concluded in September 2017 . The season is scheduled to be released on March 8 , 2018 . Contents ( hide ) 1
Cast 1.1 Main 1.2 Notable guests 2 Production 2.1 Development 2.2 Writing 2.3 Casting 2.4 Filming 3 Release 3.1 Marketing 4 References 5 External links Cast (
edit ) Further information : List of Jessica Jones characters Main ( edit ) Krysten Ritter as Jessica Jones Rachael Taylor as Patricia `` Trish '' Walker Carrie
- Anne Moss as Jeri Hogarth Eka Darville as Malcolm Ducasse Leah Gibson as Ingrid J.R.
</item 10>

<item 11>
Jessica Jones (season 2)
Retrieved August 14 , 2017 . Jump up ^ Schwartz , Terri ( January 7 , 2015 ) . `` Netflix announces ' Daredevil , ' ' Bloodline , ' ' Kimmy Schmidt ' premiere
dates '' . Zap2It . Archived from the original on January 10 , 2015 . Retrieved January 10 , 2015 . Jump up ^ Goldman , Eric ( July 28 , 2015 ) . `` Netflix On
Marvel Series Release Plan And If Punisher Could Get A Spinoff '' . IGN . Archived from the original on July 28 , 2015 . Retrieved July 28 , 2015 . Jump up ^
Weintraub , Steve ( October 12 , 2015 ) . `` Krysten Ritter & Showrunner Melissa Rosenberg Talk ' Jessica Jones ' at NYCC '' . Collider . Archived from the
original on October 14 , 2015 . Retrieved October 15 , 2015 . Jump up ^ Ryan , Maureen ( November 20 , 2015 ) .
</item 11>

<item 12>
Jessica Jones (season 2)
On Jones becoming famous after her heroics in the first season , Ritter said , `` She keeps her circle small because she does n't want people in her life , so
there 's no textbook on how to deal with new popularity or new eyes on you . '' Speaking on the social issues she hoped to tackle in the season , after covering
`` issues of choice , interracial relationships , domestic violence , ( and ) issues of consent '' while also exploring `` feminism and being a woman in this
world '' in the first , Rosenberg said , `` I 'm not quite sure yet what the social issues are that we 're dealing with ( in season 2 ) . We 're just trying to
find some resonance for ( Jessica Jones ) and a new place to push her , to give Krysten something new to play and really push the boundaries of the character .
'' After much of the first season was taken from the Alias comic book , Rosenberg wanted to continue that trend with the second season , but acknowledged that
`` the MCU is very different from the comics in terms of its mythology . In the books there were things building towards Civil War and all that , and here that
's not the case .
</item 12>

<item 13>
Jessica Jones (season 2)
On January 17 , 2016 , Netflix ordered a second season of 13 episodes . Raelle Tucker joined the season as an executive producer and writer , replacing Liz
Friedman from the first season , who departed the series to work on the pilot for the ABC series , Conviction . Writing ( edit ) Rosenberg and the season 's
writers were halfway through the writing process by August 2016 , with the scripts completed by the end of October 2016 . With The Defenders releasing before
the season , Rosenberg used the miniseries as an opportunity to help `` set up '' elements for the season , working with The Defenders executive producers and
writers Doug Petrie and Marco Ramirez to do so . Rosenberg wanted to `` continue with ( the Jessica Jones ) character '' in the season , saying , `` She 's a
very damaged character , her damage goes beyond ( David Tennant 's ) Kilgrave . There 's a lot to mine from in her backstory and in her present day situation ''
.
</item 13>

<item 14>
Jessica Jones (season 2)
Jump up ^ Ryan , Maureen ( November 20 , 2015 ) . `` ' Jessica Jones ' Showrunner Melissa Rosenberg Talks About Her Tough Heroine '' . Variety . Archived from
the original on November 21 , 2015 . Retrieved November 21 , 2015 . Jump up ^ Fitzpatrick , Kevin ( July 27 , 2016 ) . `` New ' Jessica Jones , ' ' Daredevil '
and ' Punisher ' No Earlier Than 2018 ? '' . ScreenCrush . Archived from the original on July 29 , 2016 . Retrieved July 28 , 2016 . Jump up ^ Friedlander ,
Whitney ( January 17 , 2016 ) . `` ' Jessica Jones ' Renewed for Season 2 on Netflix '' . Variety . Archived from the original on January 17 , 2016 . Retrieved
January 18 , 2016 . Jump up ^ Andreeva , Nellie ( March 31 , 2016 ) . `` ' Jessica Jones ' : Raelle Tucker Joins Netflix Series As Executive Producer '' .
</item 14>

<item 15>
Jessica Jones (season 2)
Ramirez as Oscar Notable guests ( edit ) David Tennant as Kilgrave Production ( edit ) Development ( edit ) In January 2015 , Netflix COO Ted Sarandos stated
that Jessica Jones the series was `` eligible to go into multiple seasons for sure '' and Netflix would look at `` how well ( they ) are addressing both the
Marvel fanbase but also the broader fanbase '' in terms of determining if additional seasons would be appropriate . In July 2015 , Sarandos said some of the
Defender series would `` selectively have multiple seasons as they come out of the gate , '' with series showrunner Melissa Rosenberg saying she was hopeful
Jessica Jones would get an additional season before Marvel 's The Defenders . Rosenberg later expanded on this , saying that Marvel Television and Netflix were
working out the placement of a potential second season , though `` ( i ) t might not be possible from a logistical standpoint '' to have a second season of
Jessica Jones debut before The Defenders ; Sarandos later confirmed this to be the case , stating that the season would air after The Defenders released in 2017
.
</item 15>

<item 16>
Jessica Jones (season 2)
IGN . Archived from the original on August 10 , 2016 . Retrieved August 9 , 2016 . ^ Jump up to : Ge , Linda ( January 17 , 2016 ) . `` ' Jessica Jones '
Showrunner on Season 2 : ' Her Damage Goes Beyond Killgrave ' '' . TheWrap . Archived from the original on January 18 , 2016 . Retrieved January 18 , 2016 . ^
Jump up to : Atkinson , S. ( August 18 , 2017 ) . `` ' Jessica Jones ' Season 2 Clues From Krysten Ritter Should Get Fans Jonsin ' For New Episodes '' . Bustle
. Archived from the original on August 21 , 2017 . Retrieved August 21 , 2017 . ^ Jump up to : Li , Shirley ( December 8 , 2017 ) . `` Marvel 's Jessica Jones :
David Tennant 's Kilgrave returns to torment Jessica in season 2 first look '' . Entertainment Weekly .
</item 16>

<item 17>
Jessica Jones (season 2)
Jump up ^ Radish , Christina ( January 28 , 2016 ) . `` ' Jessica Jones ' Cast on Season 2 Possibilities , Sex Scenes , and ' Luke Cage ' '' . Collider.com .
Archived from the original on January 29 , 2016 . Retrieved January 29 , 2016 . Jump up ^ Roots , Kimberley ( July 31 , 2017 ) . `` Power 's J.R. Ramirez Breaks
Down Julio 's Ultimate Mistake , Plus : What Marvel Show Is He Headed To ? '' . TVLine . Archived from the original on August 1 , 2017 . Retrieved August 1 ,
2017 . Jump up ^ Hibberd , Jame ( April 6 , 2017 ) . `` Jessica Jones casts Oscar nominee in major season 2 mystery role '' . Entertainment Weekly . Archived
from the original on April 6 , 2017 . Retrieved April 6 , 2017 . Jump up ^ Arrant , Christ ( April 6 , 2017 ) .
</item 17>

<item 18>
Jessica Jones (season 2)
Deadline.com . Archived from the original on November 19 , 2015 . Retrieved November 18 , 2015 . ^ Jump up to : Ritter , Stephanie ( May 12 , 2016 ) . Jessica
Jones Season Two Details Revealed ! ( Exclusive ! ) . Nerdist Industries . Retrieved May 14 , 2016 . Jump up ^ Schwartz , Terri ( January 17 , 2016 ) . `` How
Jessica Jones ' Final Triumph Is n't An Easy Resolution '' . IGN . Archived from the original on January 19 , 2016 . Retrieved January 19 , 2016 . Jump up ^
Goldman , Eric ( January 17 , 2016 ) . `` Jessica Jones : Rachael Taylor on Trish 's Potential Hellcat Future in Season 2 '' . IGN . Archived from the original
on January 18 , 2016 . Retrieved January 18 , 2016 . Jump up ^ Radish , Christina ( January 28 , 2016 ) .
</item 18>

<item 19>
Jessica Jones (season 2)
`` JESSICA JONES Renewed For Second Season '' . Newsarama . Archived from the original on January 18 , 2016 . Retrieved January 18 , 2016 . ^ Jump up to : Beard
, Jim ( February 3 , 2016 ) . `` Rachael Taylor Deals with Trish Walker 's Inner Demons in ' Marvel 's Jessica Jones ' '' . Marvel.com . Archived from the
original on February 5 , 2016 . Retrieved February 5 , 2016 . ^ Jump up to : Beard , Jim ( February 5 , 2016 ) . `` Carrie - Anne Moss Pays for Hogarth 's Sins
in ' Marvel 's Jessica Jones ' '' . Marvel.com . Archived from the original on February 6 , 2016 . Retrieved February 6 , 2016 . ^ Jump up to : Perry , Spencer
( August 17 , 2017 ) . `` Jessica Jones Season 2 Set Photos Tease How Kilgrave Returns '' . ComingSoon.net .
</item 19>

<item 20>
Graph query row:
title: Release of Jessica Jones season 2
release_date: March 8, 2018
</item 20>
=== END ITEM id=548274c7843b8438 ===
