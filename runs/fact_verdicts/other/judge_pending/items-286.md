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

=== ITEM id=fcc78ab26e3d4c2a ===
Gold sentences and facts:
Sentence 0: Diary of a Wimpy Kid : The Getaway Author Jeff Kinney Country United States Language English Series Diary of a Wimpy Kid Genre Children 's novel Graphic Novel Publisher Amulet Books ( US ) Puffin Books ( UK ) Publication date November 7 , 2017 ( Worldwide ) Media type Print ( hardcover ) Pages 217 story pages ( 224 altogether ) ISBN 978 - 1 - 4197 - 2545 - 6 Preceded by Double Down
  Fact 0.0: The title is Diary of a Wimpy Kid: The Getaway.
  Fact 0.1: The author is Jeff Kinney.
  Fact 0.2: The country is United States.
  Fact 0.3: The language is English.
  Fact 0.4: The series is Diary of a Wimpy Kid.
  Fact 0.5: The genres are children's novel and graphic novel.
  Fact 0.6: The publisher is Amulet Books (US).
  Fact 0.7: The publisher is Puffin Books (UK).
  Fact 0.8: The publication date is November 7, 2017 (worldwide).
  Fact 0.9: The media type is print (hardcover).
  Fact 0.10: The book has 217 story pages, 224 altogether.
  Fact 0.11: The ISBN is 978-1-4197-2545-6.
  Fact 0.12: It is preceded by Double Down.

Retrieved items:
<item 1>
Diary of a Wimpy Kid: The Getaway
They each wear some of the clothes in there ; they first head to the clubhouse , and then the putting green for golf . However , they are spotted by a security
guard , who escorts them out of the green . A family had reported them for wearing their missing clothes . They attempted a failed getaway with a golf cart ,
and are ultimately sent back to the hotel to return the clothes . They were also ejected from the hotel for theft , so they were forced to stay overnight at the
airport hotel . The next day , Susan refuses to leave the resort to leave on a high note . So they sneak in . They skip the pool and then find Rodrick 's
girlfriend with a man named Rodrigo . They go back to the beach , and scavenge for food by distracting others and then eating their food . They go to take one
more photo , but are spotted by the family who they took clothes from . The Heffleys try to escape the resort . Greg heads for the beach and windsurfs away . He
gets stuck in the dolphin swimming area , but is chased back to shore by security .
</item 1>

<item 2>
Diary of a Wimpy Kid: The Getaway
They first try the banana boat , but this is ruined when a kid using a water trampoline lands on and bursts their float . They get hungry , so they go to the
golf clubhouse which turns them down as they are not following the dress code . They go to the swim - up bar , and learn of a monkey which has been returning
there for drinks every day . They are chased away when Manny finds the TV remote , changes the channel to his favorite cartoons , and throws the remote in the
water . Greg goes to the arcade , and the family regroup later to find Rodrick . The same girl he helped earlier is now his girlfriend . In the evening , they
go to the beach bonfire and go to see turtles hatching . Just as they are prepared to leave , they begin to hatch , but they lose their way to the sea as people
are using the flashes on their phones to take photos . The next day , Susan goes to the spa and Frank goes to the gym . Rodrick then goes back to the teen zone
.
</item 2>

<item 3>
Diary of a Wimpy Kid: The Getaway
wikipedia.org/w/index.php?title=Diary_of_a_Wimpy_Kid:_The_Getaway&oldid=822122965 '' Categories : Diary of a Wimpy Kid ( series ) Hidden categories : Articles
to be expanded from August 2016 All articles to be expanded Articles needing additional references from December 2017 All articles needing additional references
Wikipedia introduction cleanup from December 2017 All pages needing cleanup Articles covered by WikiProject Wikify from December 2017 All articles covered by
WikiProject Wikify Articles with too few wikilinks from December 2017 All articles with too few wikilinks Articles with multiple maintenance issues Pages to
import images to Wikidata All articles with unsourced statements Articles with unsourced statements from December 2017 Talk Contents About Wikipedia Add links
This page was last edited on 24 January 2018 , at 14 : 44 . About Wikipedia
</item 3>

<item 4>
*Diary of a Wimpy Kid: The Getaway*, the series’ 12th book, was unveiled at a YouTube livestream celebrating the series’ 10th anniversary and released on
November 7, 2017 (except in Canada and China). Greg’s parents plan a Christmas trip to Isla de Corales, where they honeymooned. Their journey to the airport is
plagued by traffic, luggage delays, a missed shuttle, and overweight suitcases. A week after release,
</item 4>

<item 5>
Diary of a Wimpy Kid: The Getaway
The couple sit on either side of him with their baby . Greg becomes paranoid when he watches the plane 's safety video and begins to ask questions about
unfortunate events . Greg is very aggravated of the other passengers because most are n't watching the safety video . Mid flight , he feels boxed in when the
people in front recline and the person behind slides his feet on Greg 's armrest . Greg tries to recline his chair too but when he asks the flight attendant how
, he learns that he ca n't because the row behind him is an emergency exit . He tries to swap seats with Frank but Rodrick beats him to it . He stays in the
bathroom because the couple 's baby started to get annoying , but then he returns to his seat after experiencing turbulence . He somehow was able to sleep for
the rest of the flight . As they land on Christmas Day , Greg begins to understand why the family came there . They touch down and began to head to the resort ,
Isla de Corales . He is even excited by the activities the resort offer which he sees on the bus .
</item 5>

<item 6>
Diary of a Wimpy Kid: The Getaway
They enter the line for security , but a child unclips a barrier separating the lines , and everybody gets scrambled . They go through security and are delayed
again by somebody who has to remove all of his piercings . Manny then gets his toy stuck in an escalator , delaying them more . As a result , the family panic ,
grab some luggage and dash to the gate . It turns out their flight is delayed . Greg goes to dry his sock but destroys it while doing so . He hears that the
flight is overbooked , and tries to stop his family boarding in exchange of a hotel stay and $300 ( soon $500 ) , but is stopped by Susan . A replacement crew
for the plane is required and they finally board . Greg is first impressed by the plane 's first class seats before he discovers that he has to sit in economy .
However , Frank collected enough air miles because of his business trips to sit in first class . In economy , Mom , Rodrick , and Manny are seated in the right
row . Greg finds out he has three seats to himself , until a couple with a baby arrives late on board .
</item 6>

<item 7>
Jeff Kinney’s bestselling *Diary of a Wimpy Kid* series began online on FunBrain in 2004 and follows middle-schooler Greg Heffley through journal entries and
drawings. The twelfth book, *The Getaway*, followed *Double Down* and was published November 7, 2017, by Amulet in the US and Puffin in the UK. Greg’s family
heads to their parents’ former honeymoon resort, Isla de Corales, where travel
</item 7>

<item 8>
Diary of a Wimpy Kid: The Getaway
Release date ( edit ) The Getaway is the 12th book in the series , and was released everywhere except Canada and China on November 7 , 2017 . Reception ( edit )
A week since its release , it has received 4.5 / 5 stars on Waterstones with 786 reviews . References ( edit ) Jump up ^ Wimpy Kid ( 27 April 2017 ) . `` Wimpy
Kid LIVE Special 10th Anniversary Presentation and Cover Reveal of Book 12 ! '' . YouTube . Retrieved 10 December 2017 . Jump up ^ `` Cover Of New Diary Of A
Wimpy Kid Book Revealed By Jeff Kinney To Fans Worldwide At Live streamed Carnegie Hall Event Hosted By ABRAMS '' . Tristateupdate.com . Retrieved 10 December
2017 . Jump up ^ `` Diary of a Wimpy Kid : The Getaway by Jeff Kinney -- Waterstones '' . Waterstones.com . Retrieved 10 December 2017 .
</item 8>

<item 9>
The Wikipedia article about *Diary of a Wimpy Kid: The Getaway* was flagged for relying heavily on plot summary, lacking citations, having an inadequate
introduction, and needing general cleanup and more links. The page was last edited on January 24, 2018.
</item 9>

<item 10>
Diary of a Wimpy Kid (book series)
2016 ) Diary of a Wimpy Kid : The Getaway ( November 7 , 2017 ) Characters ( edit ) Main article : List of Diary of a Wimpy Kid characters Greg Heffley is a
wimpy student , who is the main character and narrator of the series . Rowley Jefferson is Greg 's childish best friend . Rodrick Heffley is Greg and Manny 's
older brother , who is rude , and the drummer in his self - titled band , Löded Diper . He usually is noted for playing tricks on Greg . Manny Heffley is Greg
and Rodrick 's spoiled younger brother , who is known to be a tattletale . Susan Heffley is Greg 's mother . She often embarrasses Greg . Frank Heffley is Greg
's father . He always wants Greg to do sports and `` to become a man , '' and does n't like giving up . Gramma is Greg 's grandmother on his mother 's side .
Fregley is Greg 's weird neighbor and classmate .
</item 10>

<item 11>
Diary of a Wimpy Kid: The Getaway
Because the pool workers could n't find the jellyfish , they have to drain the pool . They escape in the commotion , and notice Rodrick is n't there . He had
been left in the sea where they went scuba diving and had extreme sunburn . They return to the suite and decide to spend their last few days outdoors . The next
day , Greg goes to the tennis court in hopes of learning how to play tennis . Unfortunately , it was just a cage full of children with a ball machine and tennis
balls . It turns into a free - for - all , which stops suddenly when a kid recognizes Greg as the family who brought a box jellyfish to the poolside . He tries
to tell them that it was Manny 's fault , but they throw tennis balls at him . He quickly escapes the cage and goes back to the suite with his family . They
were out of things to do and want to leave the resort early ; however , Frank refuses to leave until he gets a decent meal . Manny discovers that the suitcase
they got on mistake fell and broke and also has the clothes they need to get in the clubhouse .
</item 11>

<item 12>
Diary of a Wimpy Kid: The Getaway
Waterstones.com . Retrieved 10 December 2017 . ( hide ) The Diary of a Wimpy Kid series by Jeff Kinney Novels Diary of a Wimpy Kid Rodrick Rules The Last Straw
Dog Days The Ugly Truth Cabin Fever The Third Wheel Hard Luck The Long Haul Old School Double Down The Getaway Characters Greg Heffley Film series Diary of a
Wimpy Kid Rodrick Rules Dog Days The Long Haul Retrieved from `` https://en.wikipedia.org/w/index.
</item 12>

<item 13>
A Waterstones listing for Jeff Kinney’s *Diary of a Wimpy Kid: The Getaway* was retrieved on 10 December 2017. The excerpt lists the series’ novels, from *Diary
of a Wimpy Kid* through *The Getaway*, identifies Greg Heffley as a character, and names four film adaptations: *Diary of a Wimpy Kid*, *Rodrick Rules*, *Dog
Days*, and *The Long Haul*.
</item 13>

<item 14>
*Diary of a Wimpy Kid: The Getaway* is the twelfth book in Jeff Kinney’s children’s graphic-novel series. Published worldwide on November 7, 2017, it was
released in the United States by Amulet Books and in the United Kingdom by Puffin Books. The hardcover edition has 217 story pages (224 pages total) and ISBN
978-1-4197-2545-6. It follows *Double Down*.
</item 14>

<item 15>
Diary of a Wimpy Kid: The Getaway
Diary of a Wimpy Kid : the Getaway - wikipedia Diary of a Wimpy Kid : the Getaway Jump to : navigation , search ( hide ) This article has multiple issues .
Please help improve it or discuss these issues on the talk page . ( Learn how and when to remove these template messages ) This article consists almost entirely
of a plot summary . It should be expanded to provide more balanced coverage that includes real - world context . Please edit the article to focus on discussing
the work rather than merely reiterating the plot . ( August 2016 ) ( Learn how and when to remove this template message ) This article needs additional
citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . (
December 2017 ) ( Learn how and when to remove this template message ) This article 's lead section does not adequately summarize key points of its contents .
Please consider expanding the lead to provide an accessible overview of all important aspects of the article . Please discuss this issue on the article 's talk
page .
</item 15>

<item 16>
Diary of a Wimpy Kid: The Getaway
He is even excited by the activities the resort offer which he sees on the bus . However , Frank and Susan are disappointed that the resort has since changed ,
and it is now split with a family side ( the Mild Side ) and a couple side ( the Wild Side ) . The family also discovers that they got the wrong luggage that is
locked , and their luggage was sent back home . They only have the clothes they put in their carry on luggage . They attempt to buy some new clothes , but Frank
wo n't buy them as they are too expensive . The family goes to explore the resort and end up at the pool . The Director of Fun shows up , however , and gets
everybody moving . Greg is forced to take part in two games . After this , Greg sees an iguana by the pool and is worried , so the family goes to get some lunch
. Greg and his family try to eat outside ; however , too many birds and bugs keep ruining their meals . Frank contracts a stomach bug from his water , so they
head back to the suite . The next day , Greg uses the shower which is outside .
</item 16>

<item 17>
Diary of a Wimpy Kid: The Getaway
The book was unveiled during the 2017 Diary of a Wimpy Kid Virtually Live Event which was live streamed via YouTube as part of the 10th anniversary of the first
book . The book was published and released on November 7 , 2017 . Contents ( hide ) 1 Plot 2 Release date 3 Reception 4 References Plot ( edit ) After many
frustrations , Greg Heffley 's parents decide to skip Christmas and travel by plane to Isla De Corales , the hotel they stayed at while on their honeymoon much
to Greg 's dismay . On Christmas Eve they drive to the airport , but are delayed by a series of mishaps . They encounter holiday traffic but arrive at the
airport . As they fail to unload in time at the drop off zone , Frank and Greg have to return later with the luggage . Greg steps in a slush puddle and they end
up missing the shuttle . In the airport , the family 's suitcases are too heavy , so they stuff some clothes into their carry on baggage .
</item 17>

<item 18>
Diary of a Wimpy Kid (book series)
The New York Times . Retrieved August 10 , 2015 . Jump up ^ `` USA Today : Best - Selling Books Database '' . USA Today . April 21 , 2011 . Retrieved May 7 ,
2011 . Jump up ^ `` Read the new Diary of a Wimpy Kid : The Getaway before anyone else '' . Jump up ^ `` Diary of a Wimpy Kid author Jeff Kinney is coming to
Bath and tickets are on sale today '' . Jump up ^ `` THE GETAWAY TAKES OFF ON NOVEMBER 7 , 2017 '' . Jump up ^ `` Release Date Revealed for Wimpy Kid No. 5 '' .
Publishers Weekly . May 20 , 2010 . Retrieved May 7 , 2011 . Jump up ^ Lewis , Andy ( June 27 , 2011 ) . `` Inside ' Diary of a Wimpy Kid 's ' $500 Million
Franchise '' . The Hollywood Reporter . Retrieved December 3 , 2015 .
</item 18>

<item 19>
Diary of a Wimpy Kid: The Getaway
Please discuss this issue on the article 's talk page . ( December 2017 ) This article needs more links to other articles to help integrate it into the
encyclopedia . Please help improve this article by adding links that are relevant to the context within the existing text . ( December 2017 ) ( Learn how and
when to remove this template message ) ( Learn how and when to remove this template message ) Diary of a Wimpy Kid : The Getaway Author Jeff Kinney Country
United States Language English Series Diary of a Wimpy Kid Genre Children 's novel Graphic Novel Publisher Amulet Books ( US ) Puffin Books ( UK ) Publication
date November 7 , 2017 ( Worldwide ) Media type Print ( hardcover ) Pages 217 story pages ( 224 altogether ) ISBN 978 - 1 - 4197 - 2545 - 6 Preceded by Double
Down Diary of a Wimpy Kid : The Getaway is the twelfth book in the Diary of a Wimpy Kid series by Jeff Kinney .
</item 19>

<item 20>
Diary of a Wimpy Kid (book series)
But with the Heffleys , you know what to expect from this disaster . 10 Old School November 3 , 2015 ISBN 978 - 1 - 4197 - 1701 - 7 The neighborhood is going to
cut electricity for the weekend , and as the family 's car has a fender bender , it forces Greg to go to the farm trip . Will Greg survive the electricity -
free days ? 11 Double Down November 1 , 2016 ISBN 978 - 1 - 4197 - 2344 - 5 Greg 's mom wants him to do something else than video games , so he makes a movie in
collaboration with Rowley and joins the music program . 12 The Getaway November 7 , 2017 ISBN 978 - 1 - 4197 - 2545 - 6 Instead of celebrating the holidays at
home , Greg and his family head on a tropical vacation to a resort . But what first starts as an relaxing trip , later turns into a Christmas nightmare . Will
Greg be able to turn this vacation around ?
</item 20>
=== END ITEM id=fcc78ab26e3d4c2a ===

=== ITEM id=6bbbbb8e4fd03dd5 ===
Gold sentences and facts:
Sentence 0: As a technique for drawing , the closest predecesor to the pencil was Silverpoint until in 1565 ( some sources say as early as 1500 ) , a large deposit of graphite was discovered on the approach to Grey Knotts from the hamlet of Seathwaite in Borrowdale parish , Cumbria , England . This particular deposit of graphite was extremely pure and solid , and it could easily be sawn into sticks . It remains the only large - scale deposit of graphite ever found in this solid form . Chemistry was in its infancy and the substance was thought to be a form of lead . Consequently , it was called plumbago ( Latin for `` lead ore '' ) . Because the pencil core is still referred to as `` lead '' , or a `` lead '' , many people have the misconception that the graphite in the pencil is lead , and the black core of pencils is still referred to as lead , even though it never contained the element lead . The words for pencil in German ( bleistift ) , Irish ( peann luaidhe ) , Arabic ( قلم رصاص qalam raṣāṣ ) , and some other languages literally mean lead pen .
  Fact 0.0: Before the pencil, the closest predecessor as a drawing technique was Silverpoint, until 1565 (some sources say as early as 1500).
  Fact 0.1: A large deposit of graphite was discovered on the approach to Grey Knotts from the hamlet of Seathwaite.
  Fact 0.2: The Grey Knotts graphite deposit is in Borrowdale parish, Cumbria, England.
  Fact 0.3: The graphite deposit at Grey Knotts was extremely pure and solid.
  Fact 0.4: The graphite deposit at Grey Knotts could easily be sawn into sticks.
  Fact 0.5: The Grey Knotts graphite deposit remains the only large-scale deposit of graphite ever found in this solid form.
  Fact 0.6: Chemistry was in its infancy when the graphite was found.
  Fact 0.7: The substance was thought to be a form of lead.
  Fact 0.8: The substance was called plumbago, Latin for 'lead ore'.
  Fact 0.9: The pencil core is still referred to as 'lead' or 'a lead'.
  Fact 0.10: Many people have the misconception that the graphite in the pencil is lead.
  Fact 0.11: The black core of pencils is still referred to as lead.
  Fact 0.12: The black core of pencils never contained the element lead.
  Fact 0.13: The German word for pencil, bleistift, literally means lead pen.
  Fact 0.14: The Irish word for pencil, peann luaidhe, literally means lead pen.
  Fact 0.15: The Arabic word for pencil, قلم رصاص (qalam raṣāṣ), literally means lead pen.
  Fact 0.16: Some other languages also use words for pencil that literally mean lead pen.

Retrieved items:
<item 1>
Pencil
This method of manufacture , which had been earlier discovered by the Austrian Joseph Hardtmuth , the founder of the Koh - I - Noor in 1790 , remains in use .
In 1802 , the production of graphite leads from graphite and clay was patented by the Koh - I - Noor company in Vienna . In England , pencils continued to be
made from whole sawn graphite . Henry Bessemer 's first successful invention ( 1838 ) was a method of compressing graphite powder into solid graphite thus
allowing the waste from sawing to be reused . The pencil in america Pencil , perhaps made by Henry David Thoreau , in the Concord Museum Pencil manufacturing .
The top sequence shows the old method that required pieces of graphite to be cut to size ; the lower sequence is the new , current method using rods of graphite
and clay . American colonists imported pencils from Europe until after the American Revolution . Benjamin Franklin advertised pencils for sale in his
Pennsylvania Gazette in 1729 , and George Washington used a three - inch pencil when he surveyed the Ohio Territory in 1762 .
</item 1>

<item 2>
Pencil
Retrieved 23 July 2009 . Jump up ^ `` Pencils , paint and pottery can give you lead poisoning '' . Life . 73 ( 1 ) : 46 . 7 July 1972 . Jump up ^ `` The HB
Graphite Grading Scale '' . Pencils.com . Archived from the original on 21 March 2012 . Retrieved 14 March 2012 . Jump up ^ Petroski , 1990 , `` Appendix A Jump
up ^ `` Staedtler Pencil , video '' . Archived from the original on 21 January 2013 . Retrieved 23 July 2009 . Staedtler.com Jump up ^ Petroski , 1990 Jump up ^
`` Derwent Manufacturing Process '' . Pencils.co.uk . Archived from the original on 17 May 2013 . Retrieved 23 July 2009 . Jump up ^ `` Archived copy '' .
Archived from the original on 6 February 2017 . Retrieved 5 February 2017 .
</item 2>

<item 3>
Pencil
Because graphite is soft , it requires some form of encasement . Graphite sticks were initially wrapped in string or sheepskin for stability . England would
enjoy a monopoly on the production of pencils until a method of reconstituting the graphite powder was found in 1662 in Italy . However , the distinctively
square English pencils continued to be made with sticks cut from natural graphite into the 1860s . The town of Keswick , near the original findings of block
graphite , still manufactures pencils , the factory also being the location of the Cumberland Pencil Museum . The meaning of `` graphite writing implement ''
apparently evolved late in the 16th century . Wood holders added Palomino Blackwing 602 pencils Around 1560 , an Italian couple named Simonio and Lyndiana
Bernacotti made what are likely the first blueprints for the modern , wood - encased carpentry pencil . Their version was a flat , oval , more compact type of
pencil . Their concept involved the hollowing out of a stick of juniper wood .
</item 3>

<item 4>
Pencil
Consequently , it was called plumbago ( Latin for `` lead ore '' ) . Because the pencil core is still referred to as `` lead '' , or a `` lead '' , many people
have the misconception that the graphite in the pencil is lead , and the black core of pencils is still referred to as lead , even though it never contained the
element lead . The words for pencil in German ( bleistift ) , Irish ( peann luaidhe ) , Arabic ( قلم رصاص qalam raṣāṣ ) , and some other languages literally
mean lead pen . The value of graphite would soon be realised to be enormous , mainly because it could be used to line the moulds for cannonballs ; the mines
were taken over by the Crown and were guarded . When sufficient stores of graphite had been accumulated , the mines were flooded to prevent theft until more was
required . The usefulness of graphite for pencils was discovered as well , but graphite for pencils had to be smuggled . The news of the usefulness of these
early pencils spread far and wide , attracting the attention of artists all over the known world . Because graphite is soft , it requires some form of
encasement .
</item 4>

<item 5>
Pencil
Joseph Dixon , an inventor and entrepreneur involved with the Tantiusques granite mine in Sturbridge , Massachusetts , developed a means to mass - produce
pencils . By 1870 , The Joseph Dixon Crucible Company was the world 's largest dealer and consumer of graphite and later became the contemporary Dixon
Ticonderoga pencil and art supplies company . By the end of the 19th century , over 240,000 pencils were used each day in the US . The favoured timber for
pencils was Red Cedar as it was aromatic and did not splinter when sharpened . In the early 20th century supplies of Red Cedar were dwindling so that pencil
manufacturers were forced to recycle the wood from cedar fences and barns to maintain supply . One effect of this was that `` during World War II rotary pencil
sharpeners were outlawed in Britain because they wasted so much scarce lead and wood , and pencils had to be sharpened in the more conservative manner -- with
knives . '' It was soon discovered that Incense cedar , when dyed and perfumed to resemble Red Cedar , was a suitable alternative and most pencils today are
made from this timber which is grown in managed forests .
</item 5>

<item 6>
Pencil
Archived from the original on 5 March 2016 . Retrieved 5 October 2015 . Jump up ^ Bennett , Howard J. ( 26 November 2014 ) . `` Ever wondered about the lead in
pencils ? '' . The Washington Post . ISSN 0190 - 8286 . Archived from the original on 6 November 2015 . Retrieved 5 October 2015 . Jump up ^ `` Pencil
swallowing : MedlinePlus Medical Encyclopedia '' . www.nlm.nih.gov . Archived from the original on 6 October 2015 . Retrieved 5 October 2015 . Jump up ^ ``
graphite pencils The Weekend Historian '' . umeshmadan.wordpress.com . Archived from the original on 7 October 2015 . Retrieved 5 October 2015 . Jump up ^ ``
Origins of the Pencil ( Circa 1500 -- 1565 ) : HistoryofInformation.com '' . www.historyofinformation.com . Retrieved 2016 - 10 - 29 .
</item 6>

<item 7>
Pencil
Though the archetypal pencil was an artist 's brush , the stylus , a thin metal stick used for scratching in papyrus or wax tablets , was used extensively by
the Romans and for palm - leaf manuscripts . Discovery of graphite deposit As a technique for drawing , the closest predecesor to the pencil was Silverpoint
until in 1565 ( some sources say as early as 1500 ) , a large deposit of graphite was discovered on the approach to Grey Knotts from the hamlet of Seathwaite in
Borrowdale parish , Cumbria , England . This particular deposit of graphite was extremely pure and solid , and it could easily be sawn into sticks . It remains
the only large - scale deposit of graphite ever found in this solid form . Chemistry was in its infancy and the substance was thought to be a form of lead .
Consequently , it was called plumbago ( Latin for `` lead ore '' ) .
</item 7>

<item 8>
Pencil
Their concept involved the hollowing out of a stick of juniper wood . Shortly thereafter , a superior technique was discovered : two wooden halves were carved ,
a graphite stick inserted , and the halves then glued together -- essentially the same method in use to this day . New pencils from graphite powder , and
graphite and clay The first attempt to manufacture graphite sticks from powdered graphite was in Nuremberg , Germany , in 1662 . It used a mixture of graphite ,
sulphur , and antimony . English and German pencils were not available to the French during the Napoleonic Wars ; France , under naval blockade imposed by Great
Britain , was unable to import the pure graphite sticks from the British Grey Knotts mines -- the only known source in the world . France was also unable to
import the inferior German graphite pencil substitute . It took the efforts of an officer in Napoleon 's army to change this . In 1795 , Nicolas - Jacques Conté
discovered a method of mixing powdered graphite with clay and forming the mixture into rods that were then fired in a kiln . By varying the ratio of graphite to
clay , the hardness of the graphite rod could also be varied .
</item 8>

<item 9>
Pencil
Contents ( hide ) 1 History 1.1 Camel 's hair pencil 1.2 Discovery of graphite deposit 1.3 Wood holders added 1.4 New pencils from graphite powder , and
graphite and clay 1.5 The pencil in America 1.6 Eraser attached 1.7 Pencil extenders 2 Types 2.1 By marking material 2.2 By use 2.3 By shape 2.4 By size 2.5 By
manufacture 3 Health 4 Manufacture 5 Grading and classification 5.1 Pencil hardness test 6 External colour and shape of pencils 7 Notable pencil users 8
Manufacturers 9 See also 10 References 11 Bibliography 12 Further reading 13 External links History Old Soviet colored pencils with box ( circa 1959 ) Camel 's
hair pencil Pencil , from Old French pincel , from Latin penicillus a `` little tail '' ( see penis ; pincellus is Latin from the post-classical period )
originally referred to an artist 's fine brush of camel hair , also used for writing before modern lead or chalk pencils .
</item 9>

<item 10>
Pencil
Manufacture The lead of the pencil is a mix of finely ground graphite and clay powders . Before the two substances are mixed , they are separately cleaned of
foreign matter and dried in a manner that creates large square cakes . Once the cakes have fully dried , the graphite and the clay squares are mixed together
using water . The amount of clay content added to the graphite depends on the intended pencil hardness ( lower proportions of clay makes the core softer ) , and
the amount of time spent on grinding the mixture determines the quality of the lead . The mixture is then shaped into long spaghetti - like strings ,
straightened , dried , cut , and then tempered in a kiln . The resulting strings are dipped in oil or molten wax , which seeps into the tiny holes of the
material and allows for the smooth writing ability of the pencil . A juniper or incense - cedar plank with several long parallel grooves is cut to fashion a ``
slat , '' and the graphite / clay strings are inserted into the grooves . Another grooved plank is glued on top , and the whole assembly is then cut into
individual pencils , which are then varnished or painted .
</item 10>
=== END ITEM id=6bbbbb8e4fd03dd5 ===

=== ITEM id=5bdedd774bd0ebc9 ===
Gold sentences and facts:
Sentence 0: Colonel Charles Hastings Judd (September 8, 1835 – April 18, 1890) was an American businessman, rancher, courtier and politician of the Kingdom of Hawaii.
  Fact 0.0: Charles Hastings Judd was a Colonel.
  Fact 0.1: Charles Hastings Judd was born on September 8, 1835.
  Fact 0.2: Charles Hastings Judd died on April 18, 1890.
  Fact 0.3: Charles Hastings Judd was an American businessman.
  Fact 0.4: Charles Hastings Judd was an American rancher.
  Fact 0.5: Charles Hastings Judd was an American courtier.
  Fact 0.6: Charles Hastings Judd was an American politician of the Kingdom of Hawaii.
  Fact 0.7: Charles Hastings Judd was a businessman, rancher, courtier and politician of the Kingdom of Hawaii.
Sentence 1:  He served as Chamberlain and Colonel of the military staff of King Kalākaua and traveled with the monarch on his 1881 world tour.
  Fact 1.0: Charles Hastings Judd served as Chamberlain to King Kalakaua.
  Fact 1.1: Charles Hastings Judd served as Colonel of the military staff of King Kalakaua.
  Fact 1.2: Charles Hastings Judd traveled with King Kalakaua on his 1881 world tour.
Sentence 2: Kalākaua (November 16, 1836 – January 20, 1891), born David Laʻ amea Kamananakapu Mahinulani Naloiaehuokalani Lumialani Kalākaua and sometimes called The Merrie Monarch, was the last king (and second to last monarch) of the Kingdom of Hawaiʻ i.
  Fact 2.0: Kalakaua was born on November 16, 1836.
  Fact 2.1: Kalakaua died on January 20, 1891.
  Fact 2.2: Kalakaua was born David La'amea Kamananakapu Mahinulani Naloiaehuokalani Lumialani Kalakaua.
  Fact 2.3: Kalakaua is sometimes called The Merrie Monarch.
  Fact 2.4: Kalakaua was the last king of the Kingdom of Hawaii.
  Fact 2.5: Kalakaua was the second-to-last monarch of the Kingdom of Hawaii.

Retrieved items:
<item 1>
Franz Halder
Franz Halder (30 June 1884 – 2 April 1972) was a German general and the chief of the "Oberkommando des Heeres" staff (OKH, Army High Command) from 1938 until
September 1942, when he was dismissed after frequent disagreements with Adolf Hitler.

 Until December 1941 Halder's military position corresponded to the old Chief of the General Staff position, which during World War I had been the highest
military office in the German Imperial Army.

 Halder's diary during his time as chief of OKH General Staff has been a source for authors that have written about such subjects as Hitler, World War II and
the Nazi Party.

 In William Shirer's "The Rise and Fall of the Third Reich", Halder's diary is cited hundreds of times.
</item 1>

<item 2>
Merrie Monarch Festival
The Merrie Monarch Festival is a week-long cultural festival that takes place annually in Hilo, Hawaii during the week after Easter.

 It honors King David Kalākaua, who was called the "Merrie Monarch" for his patronage of the arts and is credited with restoring many Hawaiian cultural
traditions during his reign, including the hula.

 Many "hālau hula" (schools), including some from the U.S. mainland and some international performers, attend the festival each year to participate in
exhibitions and competitions.

 The festival has received worldwide attention and is considered the most prestigious of all hula contests.
</item 2>

<item 3>
Herbert Büchs
Herbert Büchs (20 November 1913 – 19 May 1996) was a Lieutenant General of the German Air Force and a former Luftwaffe staff officer in Nazi Germany's
Oberkommando der Wehrmacht (OKW) during World War II.

 As second adjutant to General Alfred Jodl with the rank of Major he is notable for being present in the conference room when the 20 July plot bomb exploded in
1944.
</item 3>

<item 4>
Godwin Birchenough
The Very Reverend Godwin Birchenough (27 October 1880, Macclesfield, Cheshire – 3 March, 1953) was the only son of Walter Edwin Birchenough and was the grandson
of John Birchenough, a prominent Macclesfield silk manufacturer.

 Godwin Birchenough, who was also a nephew of Sir Henry Birchenough, the President of the British South Africa Company, was educated at Rugby and Oriel College,
Oxford.

 Birchenough was ordained in 1905 and was Vicar of Moor Allerton between 1913 and 1921.

 He became an honorary Canon of Chelmsford Cathedral in 1933 and in 1941 became Dean of Ripon Cathedral, becoming Dean Emeritus in 1951.

 An eminent author, he was also vice chairman of the Additional Curates Society between 1934 and 1944.

 Godwin Birchenough married Edith, daughter of Ernest Keay in 1912, he died on 3 March 1953.
</item 4>

<item 5>
Barry Rose
Barry Michael Rose OBE, FRAM, FRSCM, Hon.D.Mus, Hon.FGCM, Hon FRCO, M.Univ., (Surrey), born 24 May 1934) is a choir trainer and organist.

 He is best known for founding the choir and the pattern of daily sung Worship at the new Guildford Cathedral in 1961, and later, on 29 July 1981, directing the
music at the wedding of Charles, Prince of Wales and Diana, Princess of Wales formerly Lady Diana Frances Spencer, at St Paul's Cathedral in London.
</item 5>

<item 6>
Ludwig Beck
Ludwig August Theodor Beck (29 June 1880 – 21 July 1944) was a German general and Chief of the German General Staff during the early years of the Nazi regime in
Germany before World War II.

 Ludwig Beck was never a member of the Nazi Party, though in the early 1930s he supported Adolf Hitler's forceful denunciation of the Versailles Treaty and
belief in the need for Germany to rearm.

 Beck had grave misgivings regarding the Nazi demand that all German officers swear an oath of fealty to the person of Hitler in 1934, though he believed that
Germany needed strong government and that Hitler could successfully provide this so long as he was influenced by traditional elements within the military rather
than the SA and SS.
</item 6>

<item 7>
Marisha Chamberlin
Marisha Anne Chamberlain (born January 6, 1952) is an American writer.

 Her most recent work, the libretto for "Mortals & Angels", a collaboration with American composer Carol Barnett, premiered at Carnegie Hall in 2016, a
companion piece to their widely produced collaborative piece, "The World Beloved: A Bluegrass Mass".

 Her stage plays, both original works and adaptations are widely produced.

 Her debut novel, "The Rose Variations", was published by Soho Press in 2009.

 Her play, "Scheherazade", won the Dramatists Guild/CBS National Award, and in her screenplay version, played on public television across the country, and was
screened at the British Film Institute Festival in the category of Best of American Public Television.
</item 7>

<item 8>
Walter Dornberger
Major-General Dr. Walter Robert Dornberger (6 September 1895 – 27 June 1980) was a German Army artillery officer whose career spanned World War I and World War
II.

 He was a leader of Nazi Germany's V-2 rocket program and other projects at the Peenemünde Army Research Center.
</item 8>

<item 9>
List of Generalobersts
Generaloberst, in English Colonel General, was, in Germany and Austria-Hungary—the German "Reichswehr" and "Wehrmacht", the Austro-Hungarian Common Army, and
the East German National People's Army, as well as the respective police services—the second highest general officer rank, ranking above full general but below
general field marshal.

 It was equivalent to "Generaladmiral" in the "Kriegsmarine" until 1945, or to Flottenadmiral in the "Volksmarine" until 1990.

 The rank was the highest ordinary military rank and the highest military rank awarded in peacetime; the higher rank of general field marshal was only awarded
in wartime by the head of state.

 In general, a Generaloberst had the same privileges as a general field marshal.
</item 9>

<item 10>
Kenneth Anderson (British Army officer)
General Sir Kenneth Arthur Noel Anderson, (25 December 1891 – 29 April 1959) was a senior British Army officer who saw service in both World wars.

 He is mainly remembered as the commander of the British First Army during Operation Torch, the Allied invasion of North Africa.

 He had an outwardly reserved character and did not court popularity either with his superiors or with the public.

 His American superior, General Dwight D. Eisenhower, wrote that he was "blunt, at times to the point of rudeness".

 In consequence he is less well known than many of his contemporaries.

 Richard Mead wrote that "He handled a difficult campaign more competently than his critics suggest, but competence without flair was not good enough for a top
commander in 1944".
</item 10>

<item 11>
Arthur Tedder, 1st Baron Tedder
After the war he served as Chief of the Air Staff, in which role he advocated increased recruiting in the face of many airmen leaving the service, doubled the
size of RAF Fighter Command and implemented arrangements for the Berlin Airlift in 1948.

 After the war he held senior positions in business and academia.
</item 11>

<item 12>
Helmuth von Moltke the Younger
Helmuth Johann Ludwig von Moltke (] ; 23 May 1848 – 18 June 1916), also known as Moltke the Younger, was a nephew of "Generalfeldmarschall" (Field Marshal)
Helmuth Karl Bernhard von Moltke and served as the Chief of the German General Staff from 1906 to 1914.

 The two are often differentiated as "Moltke the Elder" and "Moltke the Younger".
</item 12>

<item 13>
Arthur Power
Admiral of the Fleet Sir Arthur John Power (12 April 1889 – 28 January 1960) was a Royal Navy officer.

 He took part in the First World War as a gunnery officer and saw action in the Dardanelles Campaign.

 During the inter-war years he commanded the gunnery school at HMS "Excellent" and then the aircraft carrier HMS "Ark Royal" .

 During the Second World War he played a leading role in the planning for the Allied invasion of Sicily and for the Allied invasion of Italy and then commanded
the naval forces for the actual landing of V Corps at Taranto in Italy in September 1943.

 He went on to be Commander-in-Chief of the East Indies Fleet in the closing stages of the war and conducted naval strikes on the Imperial Japanese Army in
Borneo and Malaya.

 After the War he became Second Sea Lord and Chief of Naval Personnel, Commander-in-Chief, Mediterranean Fleet and then Commander-in-Chief, Portsmouth.
</item 13>

<item 14>
Arthur Tedder, 1st Baron Tedder
Marshal of the Royal Air Force Arthur William Tedder, 1st Baron Tedder, {'1': ", '2': ", '3': ", '4': "} (11 July 1890 – 3 June 1967) was a senior Royal Air
Force commander.

 He was a pilot and squadron commander in the Royal Flying Corps in the First World War and he went on to serve as a senior officer in the Royal Air Force
during the inter-war years when he served in Turkey, Great Britain and the Far East.

 During the Second World War, as Air Officer Commanding RAF Middle East Command, Tedder directed air operations in the Mediterranean and North Africa, including
the evacuation of Crete and "Operation Crusader" in North Africa.

 His bombing tactics became known as the "Tedder Carpet".

 Later in the war Tedder took command of Mediterranean Air Command and in that role was closely involved in the planning of the Allied invasion of Sicily and
then the Allied invasion of Italy.

 When Operation Overlord—the invasion of France—came to be planned, Tedder was appointed Deputy Supreme Commander at Supreme Headquarters Allied Expeditionary
Force under General Eisenhower.
</item 14>

<item 15>
Richard Sherman (MP)
Richard Sherman ("fl."

 1364-1397) was an English ironmonger and property owner in Derby, who served two terms as a bailiff and served two terms as a Member of Parliament from Derby,
being chosen first in November 1384 (serving with John de Stockes) and again in 1391 (with Thomas Docking).
</item 15>

<item 16>
Algernon Willis
Admiral of the Fleet Sir Algernon Usborne Willis (17 May 1889 – 12 April 1976) was a Royal Navy officer.

 He served in the First World War and saw action at the Battle of Jutland in May 1916.

 He also served in the Second World War as Commander-in-Chief, South Atlantic in which capacity he led actions against German and Japanese raiding ships.

 He continued his war service as Flag Officer commanding 3rd Battle Squadron and Second in command of the Eastern Fleet and then as Flag Officer commanding
Force H, the force which covered North African Operations, the Allied invasion of Sicily in July 1943 and then the Allied invasion of Italy in September 1943.

 He spent the final years of the war as Commander-in-Chief, Levant, in which capacity he conducted naval operations in support of the Dodecanese Campaign, and
then as Second Sea Lord, in which capacity he arranged the manpower for the campaign in the Pacific Ocean against the Imperial Japanese Navy.

 After the war he served as Commander-in-Chief, Mediterranean Fleet, in which role he was faced with unrest in Mandatory Palestine, before he became
Commander-in-Chief, Portsmouth.
</item 16>

<item 17>
HMS Queen Elizabeth March
"HMS Queen Elizabeth March", composed by WO2 bandmaster John Morrish RM, was the winning composition for the 2012 Royal Marines Band Service March Competition,
sponsored by the Aircraft Carrier Alliance.

 The march was written for the first of the new generation, of Royal Navy Queen Elizabeth-class aircraft carriers.
</item 17>

<item 18>
Corps of Military Staff Clerks
The Corps of Military Staff Clerks was an administrative corps of the Canadian Army.

 The Headquarters Corps of Military Staff Clerks was established in 1905.
</item 18>

<item 19>
Field marshal
Field marshal (or field-marshal, abbreviated as FM) ( , ) is a very senior military rank, ordinarily senior to the general officer ranks.

 Usually it is the highest rank in an army, and when it is, few (if any) persons are appointed to it.

 It is considered as a five-star rank (OF-10) in modern-day armed forces in many countries.

 Promotion to the rank of field marshal in many countries historically required extraordinary military achievement by a general (a wartime victory).

 However, the rank has also been used as a divisional command rank and also as a brigade command rank.

 Examples of the different uses of the rank include Austria-Hungary, Prussia and Germany for an extraordinary achievement; Spain and Mexico for a divisional
command (Spanish: "mariscal de campo" ); and France, Portugal and Brazil for a brigade command (French: "maréchal de camp" , Portuguese: "marechal de campo" ).
</item 19>

<item 20>
German General Staff
The German General Staff, originally the Prussian General Staff and officially Great General Staff ("Großer Generalstab"), was a full-time body at the head of
the Prussian Army and later, the German Army, responsible for the continuous study of all aspects of war, and for drawing up and reviewing plans for
mobilization or campaign.

 It existed unofficially from 1806, and was formally established by law in 1814, the first general staff in existence.

 It was distinguished by the formal selection of its officers by intelligence and proven merit rather than patronage or wealth, and by the exhaustive and
rigorously structured training which its staff officers undertook.

 Its rise and development gave the German armed forces a decisive strategic advantage over their adversaries for nearly a century and a half.
</item 20>
=== END ITEM id=5bdedd774bd0ebc9 ===

=== ITEM id=62367b61174c14ae ===
Gold sentences and facts:
Sentence 0: Douglas Irving Pederson ( born January 31 , 1968 ) is an American football coach who is currently the head coach of the Philadelphia Eagles of the National Football League ( NFL ) . He served as the offensive coordinator of the Kansas City Chiefs from 2013 -- 2015 . He spent most of his playing career as a member of the Green Bay Packers , serving as a backup quarterback to Brett Favre and holder on placekicks , and winning Super Bowl XXXI with the team over the New England Patriots . He was also a backup to Dan Marino as a member of the Miami Dolphins , and a starting quarterback for the Eagles and Cleveland Browns .
  Fact 0.0: Douglas Irving Pederson was born on January 31, 1968.
  Fact 0.1: Douglas Irving Pederson is an American football coach.
  Fact 0.2: Douglas Irving Pederson is currently the head coach of the Philadelphia Eagles.
  Fact 0.3: The Philadelphia Eagles are a team of the National Football League (NFL).
  Fact 0.4: Douglas Irving Pederson served as the offensive coordinator of the Kansas City Chiefs from 2013 to 2015.
  Fact 0.5: Douglas Irving Pederson spent most of his playing career as a member of the Green Bay Packers.
  Fact 0.6: Douglas Irving Pederson served as a backup quarterback to Brett Favre with the Green Bay Packers.
  Fact 0.7: Douglas Irving Pederson served as holder on placekicks with the Green Bay Packers.
  Fact 0.8: Douglas Irving Pederson won Super Bowl XXXI with the Green Bay Packers over the New England Patriots.
  Fact 0.9: Douglas Irving Pederson was also a backup to Dan Marino as a member of the Miami Dolphins.
  Fact 0.10: Douglas Irving Pederson was a starting quarterback for the Philadelphia Eagles.
  Fact 0.11: Douglas Irving Pederson was a starting quarterback for the Cleveland Browns.

Retrieved items:
<item 1>
The references document Doug Pederson’s early football career through transaction notices from 1992–93, NFL.com records and game logs, and contemporary news
reports. They include his time with the Miami Dolphins, coverage of Don Shula’s 325th win, and a December 1993 report that Pederson and teammate Mike Humphrey
were no longer Dolphins.
</item 1>

<item 2>
The cited sources trace Doug Pederson’s NFL career through Packers transactions in the 1990s and his return to Green Bay in 2001, followed by a 2003 re-signing.
In 2004, he was placed on injured reserve. Afterward, he coached high school players, drawing on lessons from backing up Brett Favre, and the Eagles brought him
back in 2009. The references also cover related quarterback moves and NFL games.
</item 2>

<item 3>
Doug Pederson was born in Bellingham, Washington, in 1968. A three-sport All-State athlete at Ferndale High School, he played quarterback at Northeast Louisiana
University from 1987 to 1990 and still holds several school passing records. The Miami Dolphins signed him as an undrafted rookie in 1991, then waived him
before the regular season. The excerpt also lists his coaching career and personal life.
</item 3>

<item 4>
Doug Pederson
Jump up ^ Smith , Timothy W. ( May 17 , 1992 ) . `` Football ; Knights Do Their Part but Ca n't Gain Playoff Berth '' . The New York Times . Retrieved 2017 - 08
- 06 . Jump up ^ `` Transactions '' . The Dispatch . June 2 , 1992 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Transactions '' . The New York Times . October 8 ,
1992 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Sports Today '' . The Buffalo News . March 3 , 1993 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Transactions '' .
The New York Times . August 31 , 1993 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Transactions '' . The New York Times . September 1 , 1993 . Retrieved 2017 - 08
- 06 . Jump up ^ `` Doug Pederson '' . NFL.com .
</item 4>

<item 5>
Doug Pederson
He spent most of his playing career as a member of the Green Bay Packers , serving as a backup quarterback to Brett Favre and holder on placekicks , and winning
Super Bowl XXXI with the team over the New England Patriots . He was also a backup to Dan Marino as a member of the Miami Dolphins , and a starting quarterback
for the Eagles and Cleveland Browns . In his second season as the Eagles ' head coach , Pederson won Super Bowl LII ( also against the Patriots ) , marking the
first Super Bowl title in franchise history . He also became just the fourth person , after Mike Ditka , Tom Flores , and Tony Dungy to win a Super Bowl as both
a player and head coach . Contents ( hide ) 1 Playing career 1.1 Early years 1.2 Professional 1.2. 1 Miami Dolphins 1.2. 2 First stint with Packers 1.2. 3
Philadelphia Eagles 1.2. 4 Cleveland Browns 1.2.
</item 5>

<item 6>
Doug Pederson
Pederson was able to steer the Dolphins to the win . Pederson also served as the backup to recently acquired Steve DeBerg for the three games Mitchell missed
with injury . He briefly entered a week 14 game against the New York Giants while DeBerg was receiving stitches on his face . Mitchell returned as the Dolphins
' starter after week 15 , and Pederson was released in favor of backup DeBerg and third - string quarterback Hugh Millen on December 16 , 1993 . Pederson
re-signed with the Dolphins on April 16 , 1994 , after the season ended . He spent the entire 1994 season on the Dolphins ' active roster as the third - string
quarterback behind Marino and Bernie Kosar . On February 15 , 1995 , Pederson was selected by the Carolina Panthers in the twenty - second round of the NFL
Expansion Draft , after being placed on the Dolphins ' available players list on January 19 , but was released on May 24 , 1995 . He returned to the World
League after his release , playing with Rhein Fire . Pederson re-signed with the Dolphins again in June 1995 .
</item 6>

<item 7>
Doug Pederson
The New York Times . December 9 , 2000 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Quarterback Doug Pederson officially rejoins Packers , reports Monday ; Horacek
also added '' . packers.com . March 13 , 2001 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Packers Re-Sign QB Doug Pederson '' . packers.com. April 29 , 2003 .
Retrieved 2017 - 08 - 06 . Jump up ^ `` Giants release Collins , focus search for backup on O'Donnell '' . Buffalo News . April 29 , 2004 . Retrieved 2017 - 08
- 06 . Jump up ^ `` Packers cut former No. 1 pick Tim Couch '' . ESPN.com . September 5 , 2004 . Retrieved 2017 - 08 - 06 . Jump up ^ Stapleton , Arnie (
October 4 , 2004 ) . `` Packers Suffer A Giant Loss '' . The Washington Post .
</item 7>

<item 8>
Doug Pederson was a backup quarterback to Brett Favre in Green Bay, where he also held placekicks and won Super Bowl XXXI, and to Dan Marino in Miami. He later
started at quarterback for Philadelphia and Cleveland. In his second season coaching the Eagles, he won Super Bowl LII, the franchise’s first title. He became
the fourth person to win a Super Bowl as both player and head coach, after Mike Ditka, Tom Flores, and Tony Dungy.
</item 8>

<item 9>
Doug Pederson
Doug Pederson - wikipedia Doug Pederson Jump to : navigation , search Not to be confused with Doug Peterson . Doug Pederson Pederson in 2016 Philadelphia Eagles
Position : Head coach Born : ( 1968 - 01 - 31 ) January 31 , 1968 ( age 50 ) Bellingham , Washington Height : 6 ft 3 in ( 1.91 m ) Weight : 221 lb ( 100 kg )
Career information High school : Ferndale ( WA ) College : Northeast Louisiana Undrafted : 1991 Career history As player : Miami Dolphins ( 1991 ) * New York /
New Jersey Knights ( 1992 ) Miami Dolphins ( 1992 -- 1994 ) Carolina Panthers ( 1995 ) * Rhein Fire ( 1995 ) Miami Dolphins ( 1995 ) Green Bay Packers ( 1995 --
1998 ) Philadelphia Eagles ( 1999 ) Cleveland Browns ( 2000 ) Green Bay Packers ( 2001 -- 2004 ) * Offseason and / or practice squad member only As coach :
Calvary Baptist Academy ( 2005 -- 2008 ) Head coach Philadelphia Eagles ( 2009 -- 2010 ) Offensive quality
</item 9>

<item 10>
Doug Pederson
After spending the 1991 season as a free agent , the New York / New Jersey Knights of the World League of American Football ( WLAF ) drafted him in the fifth
round for the first pool of draft - eligible players on February 4 , 1992 . The second pool , which was drafted from on February 20 , consisted of players
allocated by NFL teams to the league . He was the backup quarterback to Reggie Slack with the Knights from March to May 1992 . After the WLAF season finished ,
he was re-signed by the Dolphins on June 2 , 1992 . Pederson spent 1992 training camp with the Dolphins , before being released during final roster cuts again .
He was subsequently re-signed to the team 's practice squad , where he practiced on the scout team until he was waived on October 8 , 1992 . He was re-signed by
the Dolphins after the season on March 3 , 1993 . After his third training camp with the Dolphins , he was waived again on August 31 , 1993 .
</item 10>

<item 11>
Green Bay acquired Jim McMahon in 1995, leaving Doug Pederson as a backup who saw no action that season. He was third-string in 1996 and 1997, earning a Super
Bowl XXXI ring. In 1998, he won the backup and placekick-holder roles; replacing Brett Favre against Minnesota, he threw two touchdowns. Re-signed annually from
2002–04, Pederson backed up Favre and held kicks. He helped beat Washington in 2002
</item 11>

<item 12>
Doug Pederson (born 1968) played quarterback at Northeast Louisiana and spent 1991–2004 with several NFL teams, chiefly as a backup to Dan Marino and Brett
Favre; he also started for Philadelphia and Cleveland. After coaching high school football, he joined Andy Reid’s staffs in Philadelphia and Kansas City. Hired
as Eagles head coach in 2016, he led the team to a 13–3 record and its first Super Bowl title, defeating New England in Super
</item 12>

<item 13>
Doug Pederson
Pederson started as the third quarterback behind Couch and Spergon Wynn , until Couch suffered a season - ending injury in week 7 . Pederson started the next
six games , posting a 1 -- 5 record . In a week 13 game against the Baltimore Ravens , he was knocked out of the game with bruised ribs and replaced with Wynn .
Wynn started the next week against the Jacksonville Jaguars , but he suffered a season - ending injury and Pederson replaced him . Pederson returned for the
final two games of the season , losing both , including a 35 -- 24 loss to his former team , the Eagles , and a 24 -- 0 shutout loss to the Tennessee Titans .
Pederson was released after the season on February 22 , 2001 . Green Bay Packers ( second stint ) ( edit ) The Packers re-signed Pederson to a one - year
contract on March 13 , 2001 , to replace backup Matt Hasselbeck , who was traded to the Seattle Seahawks . Pederson was the primary backup to Favre for the
entire 2001 season , and was the primary placekick holder in every game .
</item 13>

<item 14>
Doug Pederson, born January 31, 1968, in Bellingham, Washington, is a 6-foot-3 former NFL quarterback and Philadelphia Eagles head coach. Undrafted in 1991
after attending Northeast Louisiana, he played for several teams, including the Miami Dolphins, Philadelphia Eagles, Cleveland Browns, and Green Bay Packers.
His coaching career began at Calvary Baptist Academy (2005–08); he later joined the Eagles’ coaching staff (2009–10).
</item 14>

<item 15>
After starting six games for Cleveland in 2000 following Tim Couch’s injury, Doug Pederson went 1–5. Injuries to Pederson and replacement Spergon Wynn disrupted
the season; Pederson returned for two losses, including shutouts/defeats against Philadelphia and Tennessee, and was released in February 2001. Green Bay
re-signed him as Brett Favre’s backup and placekick holder. Pederson briefly replaced Favre in two 2001 games, but suffered
</item 15>

<item 16>
Doug Pederson
Stan Humphries ( 1986 -- 1987 ) Doug Pederson ( 1987 -- 1990 ) Wendal Lowrey ( 1991 -- 1992 ) Robert Cobb ( 1993 ) Raymond Philyaw ( 1993 -- 1996 ) Daniel
Jeremiah ( 1997 ) Andre Vige ( 1998 ) Andy Chance ( 1999 -- 2001 ) Steven Jyles ( 2002 -- 2005 ) Kinsmon Lancaster ( 2006 -- 2008 ) Trey Revell ( 2007 -- 2009 )
Cody Wells ( 2009 , 2012 ) Kolton Browning ( 2010 -- 2013 ) Brayle Brown ( 2013 ) Pete Thomas ( 2014 ) Garrett Smith ( 2015 -- 2017 ) Earnest Carrington ( 2015
) Will Collins ( 2016 ) Caleb Evans ( 2016 -- 2017 ) 1987 Northeast Louisiana Indians football -- NCAA Division I - AA national champions Teddy Garcia Jackie
Harris Stan Humphries Doug Pederson Head coach : Pat Collins Assistant coaches : Rickey Bustle Chris Scelfo Green Bay Packers Super Bowl XXXI champions 4 Brett
Favre
</item 16>

<item 17>
The references document Doug Pederson’s early NFL career, including transactions and expansion-draft coverage, 1995 roster cuts and contract extensions, and his
loss of Miami’s third-quarterback spot to McGwire. Other articles cover Dan Marino’s injury and quarterback changes involving the Packers in 1995; a transaction
citation dates to 2001.
</item 17>

<item 18>
Doug Pederson
-- 2008 ) Head coach Philadelphia Eagles ( 2009 -- 2010 ) Offensive quality control coordinator Philadelphia Eagles ( 2011 -- 2012 ) Quarterbacks coach Kansas
City Chiefs ( 2013 -- 2015 ) Offensive coordinator Philadelphia Eagles ( 2016 -- present ) Head coach Career highlights and awards As player Super Bowl champion
( XXXI ) As coach Super Bowl champion ( LII ) Career NFL statistics Pass attempts : 522 Pass completions : 286 Percentage : 54.7 TD -- INT : 12 -- 19 Passing
yards : 2,762 Passer rating : 62.3 Player stats at NFL.com Head coaching record Regular season : 20 -- 12 (. 625 ) Postseason : 3 -- 0 ( 1.000 ) Career : 23 --
12 (. 657 ) Coaching stats at PFR Douglas Irving Pederson ( born January 31 , 1968 ) is an American football coach who is currently the head coach of the
Philadelphia Eagles of the National Football League ( NFL ) . He served as the offensive coordinator of the Kansas City Chiefs from 2013 -- 2015 .
</item 18>

<item 19>
Doug Pederson
In a week 3 game against the Indianapolis Colts , Pederson replaced Favre in a blowout loss and went 4 - of - 6 for 34 yards and an interception . The next week
, a week 4 game against the New York Giants , Favre sustained a concussion in the third quarter , and Pederson replaced him at quarterback . Pederson went 7 -
of - 17 for 86 yards and an interception in the loss before he suffered a hit to his side in the third quarter that resulted in a cracked bone in his back , a
torn muscle in his side , and a broken rib . He stayed in the game up until the last snap , when he was replaced by third - string quarterback Craig Nall .
Pederson was placed on injured reserve on October 7 , ending his season . He retired in March 2005 to become a head coach at Calvary Baptist Academy . Coaching
career ( edit ) High school ( edit ) After his retirement , Pederson was hired as head football coach of Calvary Baptist Academy , a private Christian high
school in Shreveport , Louisiana .
</item 19>

<item 20>
Doug Pederson
3 Philadelphia Eagles 1.2. 4 Cleveland Browns 1.2. 5 Green Bay Packers ( second stint ) 2 Coaching career 2.1 High school 2.2 NFL assistant coaching positions
2.3 NFL head coach 2.4 Head coaching record 2.5 Coaching tree 3 Personal life 4 References 5 External links Playing career ( edit ) Early years ( edit )
Pederson was born in Bellingham , Washington , in 1968 . He attended Ferndale High School in nearby Ferndale , Washington , and was an All - State selection in
football , basketball , and baseball . After high school he graduated from Northeast Louisiana University , where he was quarterback from 1987 through 1990 . He
still holds multiple passing records at the school . Professional ( edit ) Miami Dolphins ( edit ) Pederson originally signed as a rookie free agent by the
Miami Dolphins on May 1 , 1991 , out of Northeast Louisiana University ( now University of Louisiana at Monroe ) in Monroe , Louisiana . He was waived on August
17 , 1991 , before the start of the regular season .
</item 20>
=== END ITEM id=62367b61174c14ae ===
