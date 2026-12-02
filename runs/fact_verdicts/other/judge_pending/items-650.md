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

=== ITEM id=039b77807a62ae56 ===
Gold sentences and facts:
Sentence 0: The resort is the first to be built in the complex in over seven years and the fifth to be placed in the value - priced category , along with Disney 's All - Star Sports Resort , the All - Star Music Resort , the All - Star Movies Resort , and Disney 's Pop Century Resort . Family suites opened on May 31 , 2012 , and standard rooms opened on September 15 , 2012 .
  Fact 0.0: The resort is the first to be built in the complex in over seven years.
  Fact 0.1: The resort is the fifth to be placed in the value-priced category.
  Fact 0.2: The other resorts in the value-priced category are Disney's All-Star Sports Resort, the All-Star Music Resort, the All-Star Movies Resort, and Disney's Pop Century Resort.
  Fact 0.3: Family suites opened on May 31, 2012.
  Fact 0.4: Standard rooms opened on September 15, 2012.
Sentence 1: Disney 's Art of Animation Resort Location ESPN Wide World of Sports Resort Area Resort type Value resort Opened May 31 , 2012 Theme Walt Disney characters Areas Cars Finding Nemo The Lion King The Little Mermaid Rooms 984 Suites 1,120 Green lodge yes
  Fact 1.0: Disney's Art of Animation Resort is located at the ESPN Wide World of Sports Resort area.
  Fact 1.1: Disney's Art of Animation Resort is a value resort.
  Fact 1.2: Disney's Art of Animation Resort opened on May 31, 2012.
  Fact 1.3: Disney's Art of Animation Resort has a Walt Disney characters theme.
  Fact 1.4: Disney's Art of Animation Resort has areas named Cars, Finding Nemo, The Lion King, and The Little Mermaid.
  Fact 1.5: Disney's Art of Animation Resort has 984 rooms.
  Fact 1.6: Disney's Art of Animation Resort has 1,120 suites.
  Fact 1.7: Disney's Art of Animation Resort is marked as a green lodge.

Retrieved items:
<item 1>
The Nightmare Before Christmas
( 2007 ) People Executives Edwin Catmull Roy Conli Roy E. Disney Walt Disney Don Hahn Jeffrey Katzenberg John Lasseter Peter Schneider Thomas Schumacher David
Stainton Disney 's Nine Old Men Les Clark Marc Davis Ollie Johnston Milt Kahl Ward Kimball Eric Larson John Lounsbery Wolfgang Reitherman Frank Thomas Related
topics History Disney animators ' strike Disney Renaissance Methods and technologies 12 basic principles of animation Computer Animation Production System
Disney Animation : The Illusion of Life Multiplane camera Documentaries Frank and Ollie ( 1995 ) The Sweatbox ( 2001 ) Dream On Silly Dreamer ( 2005 ) Waking
Sleeping Beauty ( 2009 ) Other Disney animation units Disney Television Animation DisneyToon Studios ( WDAS unit ) Lucasfilm Animation Marvel Animation Pixar
Animation Studios Circle 7 ( defunct ) Miscellaneous Alice Comedies Laugh - O - Gram Studio List of Disney animated shorts List of Disney theatrical animated
features unproduced Oswald the Lucky Rabbit Mickey Mouse ( film series ) Silly Symphonies Once Upon a Time Saturn Award for Best Fantasy Film The Golden Voyage
of Sinbad ( 1973 ) Doc Savage : The Man of Bronze ( 1974 / 75 ) The Holes ( 1976 ) Oh ,
</item 1>

<item 2>
Alice in Wonderland (1951 film)
) Wreck - It Ralph ( 2012 ) Frozen ( 2013 ) Big Hero 6 ( 2014 ) Zootopia ( 2016 ) Moana ( 2016 ) Ralph Breaks the Internet : Wreck - It Ralph 2 ( 2018 ) Frozen
2 ( 2019 ) Live - action films with animation The Reluctant Dragon ( 1941 ) Victory Through Air Power ( 1943 ) Song of the South ( 1946 ) So Dear to My Heart (
1948 ) Mary Poppins ( 1964 ) Bedknobs and Broomsticks ( 1971 ) Pete 's Dragon ( 1977 ) Who Framed Roger Rabbit ( 1988 ) Enchanted ( 2007 ) DisneyToon Studios
films DuckTales the Movie : Treasure of the Lost Lamp ( 1990 ) A Goofy Movie ( 1995 ) The Tigger Movie ( 2000 ) Return to Never Land ( 2002 ) The Jungle Book 2
( 2003 ) Piglet 's Big Movie ( 2003 ) Pooh 's Heffalump Movie ( 2005 ) Bambi II (
</item 2>

<item 3>
The Nightmare Before Christmas
1988 ) The Little Mermaid ( 1989 ) The Rescuers Down Under ( 1990 ) Beauty and the Beast ( 1991 ) Aladdin ( 1992 ) The Lion King ( 1994 ) Pocahontas ( 1995 )
The Hunchback of Notre Dame ( 1996 ) Hercules ( 1997 ) Mulan ( 1998 ) Tarzan ( 1999 ) Fantasia 2000 ( 1999 ) Dinosaur ( 2000 ) The Emperor 's New Groove ( 2000
) Atlantis : The Lost Empire ( 2001 ) Lilo & Stitch ( 2002 ) Treasure Planet ( 2002 ) Brother Bear ( 2003 ) Home on the Range ( 2004 ) Chicken Little ( 2005 )
Meet the Robinsons ( 2007 ) Bolt ( 2008 ) The Princess and the Frog ( 2009 ) Tangled ( 2010 ) Winnie the Pooh ( 2011 ) Wreck - It Ralph ( 2012 ) Frozen ( 2013 )
Big Hero 6 ( 2014 ) Zootopia ( 2016 ) Moana ( 2016 )
</item 3>

<item 4>
Academy Award for Best Animated Feature
Book Portal Academy Award for Best Animated Feature Shrek -- Aron Warner ( 2001 ) Spirited Away -- Hayao Miyazaki ( 2002 ) Finding Nemo -- Andrew Stanton ( 2003
) The Incredibles -- Brad Bird ( 2004 ) Wallace & Gromit : The Curse of the Were - Rabbit -- Nick Park and Steve Box ( 2005 ) Happy Feet -- George Miller ( 2006
) Ratatouille -- Brad Bird ( 2007 ) WALL - E -- Andrew Stanton ( 2008 ) Up -- Pete Docter ( 2009 ) Toy Story 3 -- Lee Unkrich ( 2010 ) Rango -- Gore Verbinski (
2011 ) Brave -- Mark Andrews and Brenda Chapman ( 2012 ) Frozen -- Chris Buck , Jennifer Lee , and Peter Del Vecho ( 2013 ) Big Hero 6 -- Don Hall , Chris
Williams , and Roy Conli ( 2014 ) Inside Out -- Pete Docter and Jonas Rivera ( 2015 ) Zootopia -- Byron Howard , Rich Moore , and Clark Spencer ( 2016 )
Retrieved from `` https://en.wikipedia.org/w/index.
</item 4>

<item 5>
List of Disney animated universe characters
) The Many Adventures of Winnie the Pooh ( 1977 ) The Rescuers ( 1977 ) The Fox and the Hound ( 1981 ) The Black Cauldron ( 1985 ) The Great Mouse Detective (
1986 ) Oliver & Company ( 1988 ) The Little Mermaid ( 1989 ) The Rescuers Down Under ( 1990 ) Beauty and the Beast ( 1991 ) Aladdin ( 1992 ) The Lion King (
1994 ) Pocahontas ( 1995 ) The Hunchback of Notre Dame ( 1996 ) Hercules ( 1997 ) Mulan ( 1998 ) Tarzan ( 1999 ) Fantasia 2000 ( 1999 ) Dinosaur ( 2000 ) The
Emperor 's New Groove ( 2000 ) Atlantis : The Lost Empire ( 2001 ) Lilo & Stitch ( 2002 ) Treasure Planet ( 2002 ) Brother Bear ( 2003 ) Home on the Range (
2004 ) Chicken Little ( 2005 ) Meet the Robinsons ( 2007 ) Bolt ( 2008 ) The Princess and the Frog (
</item 5>

<item 6>
Disney's Art of Animation Resort
Theming ( edit ) The resort is designed `` with families in mind . '' It features four of Disney 's popular character themes : Cars , Finding Nemo , The Lion
King , and The Little Mermaid . Much like the other Disney Value Resorts , giant versions of various items are built around the hotel on each of the ten wings ,
such as a 35 - foot ( 11 m ) model of King Triton . In total , there are 1,984 rooms. of which 1,120 are family suites capable of housing up to six people ,
featuring living rooms and bedrooms . The remaining 864 sport the standard value layout . The resort has a total of ten buildings , as well as three themed
pools . Finding Nemo : The Finding Nemo section of the resort is themed with the ocean setting featured in the film , with underwater plant and animal
decorations throughout the buildings . This is the first area of the resort , which opened on May 31 , 2012 . Cars : The Cars section of the resort is themed
like the Cozy Cone Motel that has featured in the film .
</item 6>

<item 7>
Alice in Wonderland (1951 film)
( 2007 ) People Executives Edwin Catmull Roy Conli Roy E. Disney Walt Disney Don Hahn Jeffrey Katzenberg John Lasseter Peter Schneider Thomas Schumacher David
Stainton Disney 's Nine Old Men Les Clark Marc Davis Ollie Johnston Milt Kahl Ward Kimball Eric Larson John Lounsbery Wolfgang Reitherman Frank Thomas Related
topics History Disney animators ' strike Disney Renaissance Methods and technologies 12 basic principles of animation Computer Animation Production System
Disney Animation : The Illusion of Life Multiplane camera Documentaries Frank and Ollie ( 1995 ) The Sweatbox ( 2001 ) Dream On Silly Dreamer ( 2005 ) Waking
Sleeping Beauty ( 2009 ) Other Disney animation units Disney Television Animation DisneyToon Studios ( WDAS unit ) Lucasfilm Animation Marvel Animation Pixar
Animation Studios Circle 7 ( defunct ) Miscellaneous Alice Comedies Laugh - O - Gram Studio List of Disney animated shorts List of Disney theatrical animated
features unproduced Oswald the Lucky Rabbit Mickey Mouse ( film series ) Silly Symphonies Once Upon a Time GND : 4478992 - 0 Retrieved from ``
https://en.wikipedia.
</item 7>

<item 8>
Alice in Wonderland (1951 film)
( 1995 ) The Hunchback of Notre Dame ( 1996 ) Hercules ( 1997 ) Mulan ( 1998 ) Tarzan ( 1999 ) Fantasia 2000 ( 1999 ) Dinosaur ( 2000 ) The Emperor 's New
Groove ( 2000 ) Atlantis : The Lost Empire ( 2001 ) Lilo & Stitch ( 2002 ) Treasure Planet ( 2002 ) Brother Bear ( 2003 ) Home on the Range ( 2004 ) Chicken
Little ( 2005 ) Meet the Robinsons ( 2007 ) Bolt ( 2008 ) The Princess and the Frog ( 2009 ) Tangled ( 2010 ) Winnie the Pooh ( 2011 ) Wreck - It Ralph ( 2012 )
Frozen ( 2013 ) Big Hero 6 ( 2014 ) Zootopia ( 2016 ) Moana ( 2016 ) Upcoming films Ralph Breaks the Internet : Wreck - It Ralph 2 ( 2018 ) Frozen 2 ( 2019 )
Associated productions The Reluctant Dragon ( 1941 ) Victory Through Air Power ( 1943
</item 8>

<item 9>
Tangled: The Series
to a New World The Little Mermaid II : Return to the Sea Cinderella II : Dreams Come True Cinderella III : A Twist in Time Mulan II Tangled : Before Ever After
Prequels Beauty and the Beast : Belle 's Magical World The Little Mermaid : Ariel 's Beginning Shorts Tangled Ever After The Legend of Mor'du Disney Princess
Enchanted Tales : Follow Your Dreams ( DTV 2 shorts ) Live - action Maleficent Cinderella Beauty and the Beast Aladdin Television The Little Mermaid Aladdin
Sing Me a Story with Belle Tangled : The Series Albums Disney 's Princess Favorites Disney Princess : The Ultimate Song Collection Disney Princess Tea Party
Ultimate Disney Princess Related If You Can Dream Mickey 's Pirate and Princess Party Sofia the First Disney Princess : Enchanted Journey Kingdom Hearts Disney
Princess : My Fairytale Adventure Disney 's Descendants Descendants 2 Descendants : Wicked World Descendants : School of Secrets The 7D Elena of Avalor Elena
and the Secret of Avalor List of Disney Princess firsts Category `` Rapunzel '' by the Brothers Grimm Literature Grimms ' Fairy Tales ( 1812 ) Rapunzel ( 1998 )
Related myths and tales Danaë
</item 9>

<item 10>
The Nightmare Before Christmas
) Brother Bear ( 2003 ) Home on the Range ( 2004 ) Chicken Little ( 2005 ) Meet the Robinsons ( 2007 ) Bolt ( 2008 ) The Princess and the Frog ( 2009 ) Tangled
( 2010 ) Winnie the Pooh ( 2011 ) Wreck - It Ralph ( 2012 ) Frozen ( 2013 ) Big Hero 6 ( 2014 ) Zootopia ( 2016 ) Moana ( 2016 ) Ralph Breaks the Internet :
Wreck - It Ralph 2 ( 2018 ) Frozen 2 ( 2019 ) Live - action films with animation The Reluctant Dragon ( 1941 ) Victory Through Air Power ( 1943 ) Song of the
South ( 1946 ) So Dear to My Heart ( 1948 ) Mary Poppins ( 1964 ) Bedknobs and Broomsticks ( 1971 ) Pete 's Dragon ( 1977 ) Who Framed Roger Rabbit ( 1988 )
Enchanted ( 2007 ) DisneyToon Studios films DuckTales the Movie : Treasure of the Lost Lamp ( 1990 ) A Goofy Movie (
</item 10>

<item 11>
The Nightmare Before Christmas
1963 ) The Jungle Book ( 1967 ) The Aristocats ( 1970 ) Robin Hood ( 1973 ) The Many Adventures of Winnie the Pooh ( 1977 ) The Rescuers ( 1977 ) The Fox and
the Hound ( 1981 ) The Black Cauldron ( 1985 ) The Great Mouse Detective ( 1986 ) Oliver & Company ( 1988 ) The Little Mermaid ( 1989 ) The Rescuers Down Under
( 1990 ) Beauty and the Beast ( 1991 ) Aladdin ( 1992 ) The Lion King ( 1994 ) Pocahontas ( 1995 ) The Hunchback of Notre Dame ( 1996 ) Hercules ( 1997 ) Mulan
( 1998 ) Tarzan ( 1999 ) Fantasia 2000 ( 1999 ) Dinosaur ( 2000 ) The Emperor 's New Groove ( 2000 ) Atlantis : The Lost Empire ( 2001 ) Lilo & Stitch ( 2002 )
Treasure Planet ( 2002 ) Brother Bear ( 2003 ) Home on the Range ( 2004 ) Chicken Little (
</item 11>

<item 12>
Alice in Wonderland (1951 film)
( 1985 ) The Great Mouse Detective ( 1986 ) Oliver & Company ( 1988 ) The Little Mermaid ( 1989 ) The Rescuers Down Under ( 1990 ) Beauty and the Beast ( 1991 )
Aladdin ( 1992 ) The Lion King ( 1994 ) Pocahontas ( 1995 ) The Hunchback of Notre Dame ( 1996 ) Hercules ( 1997 ) Mulan ( 1998 ) Tarzan ( 1999 ) Fantasia 2000
( 1999 ) Dinosaur ( 2000 ) The Emperor 's New Groove ( 2000 ) Atlantis : The Lost Empire ( 2001 ) Lilo & Stitch ( 2002 ) Treasure Planet ( 2002 ) Brother Bear (
2003 ) Home on the Range ( 2004 ) Chicken Little ( 2005 ) Meet the Robinsons ( 2007 ) Bolt ( 2008 ) The Princess and the Frog ( 2009 ) Tangled ( 2010 ) Winnie
the Pooh ( 2011 ) Wreck - It Ralph ( 2012 ) Frozen ( 2013 ) Big Hero
</item 12>

<item 13>
Disney's Art of Animation Resort
Resort buildings are themed with the movie 's characters , including Lightning McQueen , Sally , Mater , and Luigi and Guido . The second section of the resort
opened on June 18 , 2012 . The Lion King : The Lion King section of the resort features a `` natural '' setting , such as that found in the wild . The third
section of the resort opened its doors on August 10 , 2012 . The Little Mermaid : The Little Mermaid section of the resort is themed with 600 cutout objects on
resort balconies. `` Under the Sea '' decorations are incorporated throughout the section . This section of the resort has exterior walkways , where the other
sections have enclosed interior walkways between the rooms . ( This section uses a couple of buildings that were originally built for Pop Century 's ``
Legendary Years '' section before construction halted , which left them unfinished for years . ) It opened on September 15 , 2012 , as the fourth and final
section of the resort . Dining and shopping ( edit ) Landscape of Flavors - a food court selling American cuisine and deli style market items .
</item 13>

<item 14>
Disney's Art of Animation Resort
Floridian Resort & Spa Boulder Ridge Villas at Disney 's Wilderness Lodge Copper Creek Villas & Cabins at Disney 's Wilderness Lodge Epcot Resort Area Disney 's
Beach Club Resort Disney 's BoardWalk Inn Disney 's Yacht Club Resort Star Wars Hotel Disney 's Caribbean Beach Resort None Disney 's Beach Club Villas Disney
's BoardWalk Villas Disney Riviera Resort Animal Kingdom Resort Area Disney 's Animal Kingdom Lodge Disney 's Coronado Springs Resort Disney 's All - Star
Movies Resort Disney 's All - Star Music Resort Disney 's All - Star Sports Resort Disney 's Animal Kingdom Villas Disney Springs Resort Area None Disney 's
Port Orleans Resort - French Quarter Disney 's Port Orleans Resort - Riverside None Disney 's Old Key West Resort Disney 's Saratoga Springs Resort & Spa ESPN
Wide World of Sports Resort Area None None Disney 's Art of Animation Resort Disney 's Pop Century Resort None Campsites and cabins Disney 's Fort Wilderness
Resort & Campground Residental Golden Oak at Walt Disney World Resort Non-Disney Resorts B Resort & Spa Best Western Buena Vista Palace Doubletree Four Seasons
Hilton Holiday Inn Shades of Green Walt Disney World Dolphin Walt Disney World Swan Wyndham
</item 14>

<item 15>
Alice in Wonderland (1951 film)
Theme parks ( edit ) Alice at Disneyland , 2012 . Costumed versions of Alice , The Mad Hatter , The White Rabbit , The Queen of Hearts , Tweedledum , and
Tweedledee make regular appearances at the Disney theme parks and resorts , and other characters from the film ( including the Walrus and the March Hare ) have
featured in the theme parks . More famously , all five Disneyland - style theme parks feature Mad Tea Party , a teacups ride based on Disney 's adaptation of
Alice in Wonderland . Alice in Wonderland is also frequently featured in many parades and shows in the Disney Theme Parks , including The Main Street Electrical
Parade , SpectroMagic , Fantasmic ! , Dreamlights , The Move It ! Shake It ! Celebrate It ! Street Party and Walt Disney 's Parade of Dreams . Disneyland
contains a dark ride based on the film in addition to the teacups , and Disneyland Paris also contains a hedge maze called Alice 's Curious Labyrinth , which
takes its inspiration from the film .
</item 15>

<item 16>
Disney's Art of Animation Resort
The Landscape of Flavors Food Court serves omelets , pancakes , French toast , pizza , pasta , sandwiches , salads , burgers , burritos , ice cream and bakery
items . The food court seats 606 people . Pizza Delivery - pizza , sandwiches , salad , dessert and beverages are available in the evening for delivery to guest
rooms . Ink & Paint Shop - gift shop that offers a range of items from Disney souvenirs to Disney 's Art of Animation themed clothing . The store also has
grocery section that sells items including snacks , liquor , drinks , and sundries . Gallery ( edit ) Wikimedia Commons has media related to Disney 's Art of
Animation Resort . Sign at the entrance to the Art of Animation Resort Exterior of Animation Hall , central hall of the resort Swimming pool within the Finding
Nemo section of the resort References ( edit ) Jump up ^ `` Disney 's Art of Animation Resort '' . ^ Jump up to : `` New Disney hotel : Disney to build 2,000 -
room hotel dubbed Disney 's Art of Animation Resort '' . TheDailyDisney.com . Retrieved June 6 , 2010 .
</item 16>

<item 17>
Disney's Art of Animation Resort
Four Seasons Hilton Holiday Inn Shades of Green Walt Disney World Dolphin Walt Disney World Swan Wyndham Coordinates : 28 ° 21 ′ 0.98 '' N 81 ° 32 ′ 54.59 '' W
﻿ / ﻿ 28.3502722 ° N 81.5484972 ° W ﻿ / 28.3502722 ; - 81.5484972 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Disney%27s_Art_of_Animation_Resort&oldid=799926127 '' Categories : Walt Disney World Hotels in Walt Disney World
Resort Hotel buildings completed in 2012 Hidden categories : Use mdy dates from September 2017 Coordinates on Wikidata Talk About Wikipedia Français Edit links
This page was last edited on 10 September 2017 , at 17 : 08 . About Wikipedia
</item 17>

<item 18>
Disney's Art of Animation Resort
Disney 's Art of Animation resort - wikipedia Disney 's Art of Animation resort Jump to : navigation , search Disney 's Art of Animation Resort Location ESPN
Wide World of Sports Resort Area Resort type Value resort Opened May 31 , 2012 Theme Walt Disney characters Areas Cars Finding Nemo The Lion King The Little
Mermaid Rooms 984 Suites 1,120 Green lodge yes Disney 's Art of Animation Resort is a resort within Walt Disney World Resort in Lake Buena Vista , Florida . It
is located where construction on the unfinished half of Disney 's Pop Century Resort was started but later abandoned after the September 11 attacks . The resort
is the first to be built in the complex in over seven years and the fifth to be placed in the value - priced category , along with Disney 's All - Star Sports
Resort , the All - Star Music Resort , the All - Star Movies Resort , and Disney 's Pop Century Resort . Family suites opened on May 31 , 2012 , and standard
rooms opened on September 15 , 2012 . Overview ( edit ) An incomplete Pop Century Legendary Years building can be seen across the Hourglass Lake .
</item 18>

<item 19>
Disney's Art of Animation Resort
The Generation Gap Bridge would have connected both halves of the resort . Originally , the land the Art of Animation Resort occupies was planned to be part of
Disney 's Pop Century Resort as part of the `` Legendary Years '' section . Several buildings were constructed for these plans , some even to the point of
adding decorative details . While one - half of Pop Century ( the `` Classic Years '' ) opened in 2003 , the other half was left abandoned following the tourism
halt after the September 11 attacks on the United States . Disney started to prepare the land for the resort in January 2010 , and construction began in the
summer of that year . At the time of this announcement on May 12 , 2010 , Disney did not say how much construction is expecting to cost , but it was mentioned
that approximately 800 jobs would be produced . When the `` Legendary Years '' buildings were first being made , a bridge named the Generation Gap Bridge was
constructed to connect both parts of Pop Century and made them accessible to each other . The bridge connects Pop Century to the Finding Nemo section of the Art
of Animation Resort . Theming ( edit ) The resort is designed `` with families in mind . ''
</item 19>

<item 20>
Disney's Art of Animation Resort
TheDailyDisney.com . Retrieved June 6 , 2010 . ^ Jump up to : `` More details on Disney 's Art of Animation Resort '' . TheDisneyBlog.com . Retrieved June 10 ,
2010 . Jump up ^ `` Disney 's Art of Animation Resort Unveiled `` Disney Parks Blog '' . Disneyparks.disney.go.com . May 12 , 2010 . Retrieved June 6 , 2010 .
Jump up ^ `` First look at new Art of Animation Resort concept art and rooms shown at Destination D: Walt Disney World '' . Inside the Magic . External links (
edit ) Official website Art of Animation Photo Gallery at HanBan Photos Walt Disney World Resorts Location Deluxe Moderate Value Deluxe Villa / Disney Vacation
Club Magic Kingdom Resort Area Disney 's Contemporary Resort Disney 's Grand Floridian Resort & Spa Disney 's Polynesian Village Resort Disney 's Wilderness
Lodge None None Bay Lake Tower at Disney 's Contemporary Resort Disney 's Polynesian Villas & Bungalows The Villas at Disney 's Grand Floridian Resort & Spa
Boulder Ridge Villas at Disney 's Wilderness Lodge Copper Creek Villas &
</item 20>
=== END ITEM id=039b77807a62ae56 ===

=== ITEM id=84281c4743215717 ===
Gold sentences and facts:
Sentence 0: Rigor mortis is very important in meat technology . The onset of rigor mortis and its resolution partially determine the tenderness of meat . If the post-slaughter meat is immediately chilled to 15 ° C ( 59 ° F ) , a phenomenon known as cold shortening occurs , whereby the muscle sarcomeres shrink to a third of their original length .
  Fact 0.0: Rigor mortis is very important in meat technology
  Fact 0.1: The onset of rigor mortis partially determines the tenderness of meat
  Fact 0.2: The resolution of rigor mortis partially determines the tenderness of meat
  Fact 0.3: If post-slaughter meat is immediately chilled to 15 °C (59 °F), a phenomenon known as cold shortening occurs
  Fact 0.4: Cold shortening is the phenomenon that occurs when post-slaughter meat is immediately chilled to 15 °C (59 °F)
  Fact 0.5: In cold shortening, the muscle sarcomeres shrink to a third of their original length

Retrieved items:
<item 1>
Rigor mortis
The sequence may be due to different lactic acid levels among different muscles , which is directly related to the difference in glycogen levels and different
types of muscle fibers . Rigor mortis then spreads to the other muscles , including the internal organs , within the next four to six hours . The onset of rigor
mortis is affected by the individual 's age , sex , physical condition , and muscular build . Rigor mortis may not be perceivable in many infant and child
corpses due to their smaller muscle mass . Applications in meat industry ( edit ) Rigor mortis is very important in meat technology . The onset of rigor mortis
and its resolution partially determine the tenderness of meat . If the post-slaughter meat is immediately chilled to 15 ° C ( 59 ° F ) , a phenomenon known as
cold shortening occurs , whereby the muscle sarcomeres shrink to a third of their original length . Cold shortening is caused by the release of stored calcium
ions from the sarcoplasmic reticulum of muscle fibers , in response to the cold stimulus . The calcium ions trigger powerful muscle contraction aided by ATP
molecules .
</item 1>

<item 2>
Rigor mortis
Rigor mortis - wikipedia Rigor mortis Jump to : navigation , search This article is about the sign of death . For other uses , see Rigor mortis ( disambiguation
) . Stages of death Pallor mortis Algor mortis Rigor mortis Livor mortis Putrefaction Decomposition Skeletonization Fossilization Rigor mortis ( Latin : rigor
`` stiffness '' , mortis `` of death '' ) or postmortem rigidity , the third stage of death , is one of the recognizable signs of death , caused by chemical
changes in the muscles post mortem , which cause the limbs of the corpse to stiffen . In humans , rigor mortis can occur as soon as 4 hours post mortem .
Contents ( hide ) 1 Physiology 2 Physical changes 3 Applications in meat industry 4 Application in forensic pathology 5 See also 6 References 7 Bibliography
Physiology ( edit ) After death , respiration in an organism ceases , depleting the source of oxygen used in the making of adenosine triphosphate ( ATP ) .
</item 2>

<item 3>
Rigor mortis
ATP is required to cause separation of the actin - myosin cross-bridges during relaxation of muscle . When oxygen is no longer present , the body may continue
to produce ATP via anaerobic glycolysis . When the body 's glycogen is depleted , the ATP concentration diminishes , and the body enters rigor mortis because it
is unable to break those bridges . Additionally , calcium enters the cytosol after death . Calcium is released into the cytosol due to the deterioration of the
sarcoplasmic reticulum . Also , the breakdown of the sarcolemma causes additional calcium to enter the cytosol . The calcium activates the formation of actin -
myosin cross-bridging . Once calcium is introduced into the cytosol , it binds to the troponin of thin filaments , which causes the troponin - tropomyosin
complex to change shape and allow the myosin heads to bind to the active sites of actin proteins .
</item 3>

<item 4>
Rigor mortis
Web . 4 December 2011 . < http://health.howstuffworks.com/diseases-conditions/death-dying/rigor-mortis-cause2.htm > Jump up ^ Estimating The Time of Death ,
ExploreForensics < http://www.exploreforensics.co.uk/estimating-the-time-of-death.html Bibliography ( edit ) Bear , Mark F ; Connors , Barry W. ; Paradiso ,
Michael A. , Neuroscience , Exploring the Brain , Philadelphia : Lippincott Williams & Wilkins ; Third Edition ( 1 February 2006 ) . ISBN 0 - 7817 - 6003 - 8
Robert G. Mayer , `` Embalming : history , theory , and practice '' , McGraw - Hill Professional , 2005 , ISBN 0 - 07 - 143950 - 1 `` Rigor Mortis and Other
Postmortem Changes - Burial , Body , Life , Cause , Time , Person , Human , Putrefaction . '' Encyclopedia of Death and Dying. 2011 . Web . 4 December 2011 .
</item 4>

<item 5>
Rigor mortis
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 5>

<item 6>
Rigor mortis
Journal of Food Sciences . 25 ( 1 ) : 73 -- 87 . doi : 10.1111 / j. 1365 - 2621.1960. tb17938. x . Retrieved 2 December 2015 . Jump up ^ About.com Jump up ^ ``
Classroom Resources - Argonne National Laboratory '' . Jump up ^ `` Rigor Mortis and Other Postmortem Changes - Burial , Body , Life , Cause , Time , Person ,
Human , Putrefaction . '' Encyclopedia of Death and Dying. 2011 . Web . 4 December 2011 . <
http://www.deathreference.com/Py-Se/Rigor-Mortis-and-Other-Postmortem-Changes.html > . Jump up ^ `` New Zealand Journal of Agricultural Research '' . Jump up ^
Peress , Robin . `` Discovery Health `` Rigor Mortis at the Crime Scene '' '' Discovery Health `` Health Guides '' Discovery Fit & Health , 2011 . Web . 4
December 2011 .
</item 6>

<item 7>
Rigor mortis
In rigor mortis myosin heads continue binding with the active sites of actin proteins via adenosine diphosphate ( ADP ) , and the muscle is unable to relax
until further enzyme activity degrades the complex . Normal relaxation would occur by replacing ADP with ATP , which would destabilize the myosin - actin bond
and break the cross-bridge . However , as ATP is absent , there must be a breakdown of muscle tissue by enzymes ( endogenous or bacterial ) during decomposition
. As part of the process of decomposition , the myosin heads are degraded by the enzymes , allowing the muscle contraction to release and the body to relax .
Decomposition of the myofilaments occurs 48 to 60 hours after the peak of rigor mortis , which occurs approximately 13 hours after death . Physical Changes (
edit ) At the time of death , a condition called `` primary flaccidity '' occurs . Following this , the muscles stiffen in rigor mortis . All muscles in the
body are affected . Starting between two and six hours following death , rigor mortis begins with the eyelids , neck , and jaw .
</item 7>

<item 8>
Rigor mortis
The calcium ions trigger powerful muscle contraction aided by ATP molecules . To prevent cold shortening , a process known as electrical stimulation is carried
out , especially in beef carcasses , immediately after slaughter and skinning . In this process , the carcass is stimulated with alternating current , causing
it to contract and relax , which depletes the ATP reserve from the carcass and prevents cold shortening . Application in forensic pathology ( edit ) The degree
of rigor mortis may be used in forensic pathology , to determine the approximate time of death . A dead body holds its position as rigor mortis sets in . If the
body is moved after death , but before rigor mortis begins , forensic techniques such as livor mortis can be applied . If the position in which a body is found
does not match the location where it is found ( for example , if it is flat on its back with one arm sticking straight up ) , that could mean someone moved it .
Several factors also affect the progression of rigor mortis , and investigators take these into account when estimating the time of death . One such factor is
the ambient temperature .
</item 8>

<item 9>
Rigor mortis
One such factor is the ambient temperature . When conditions are warm , the onset and pace of rigor mortis are sped up by providing a conducive environment for
the metabolic processes that cause decay . Low temperatures , however , slow them down . Therefore , for a person who dies outside in frozen conditions rigor
mortis may last several days more than normal , so investigators may have to abandon it as a tool for determining time of death . See also ( edit ) Cadaveric
spasm References ( edit ) ^ Jump up to : Saladin , K.S. 2010 . Anatomy & Physiology : 6th edition . McGraw - Hill . ^ Jump up to : Hall , John E. , and Arthur
C. Guyton . Guyton and Hall Textbook of Medical Physiology . Philadelphia , PA : Saunders / Elsevier , 2011 . MD Consult . Web . 26 Jan. 2015 . Jump up ^
Fremery , Donald ( 3 February 1959 ) . `` Biochemistry of Chicken Muscle as Related to Rigor Mortis and Tenderization '' . Journal of Food Sciences . 25 ( 1 ) :
73 -- 87 .
</item 9>

<item 10>
Rigor mortis
2011 . Web . 4 December 2011 . < http://www.deathreference.com/Py-Se/Rigor-Mortis-and-Other-Postmortem-Changes.html > . Saladin , Kenneth . Anatomy and
Physiology : The Unity of Form and Function , 6th ed . McGraw - Hill . New York , 2012 . Peress , Robin . `` Discovery Health `` Rigor Mortis at the Crime Scene
'' '' Discovery Health `` Health Guides '' Discovery Fit & Health , 2011 . Web . 4 December 2011 . <
http://health.howstuffworks.com/diseases-conditions/death-dying/rigor-mortis-cause2.htm > . Death Outline In medicine Cell death Necrosis Avascular necrosis
Coagulative necrosis Liquefactive necrosis Gangrenous necrosis Caseous necrosis Fat necrosis Fibrinoid necrosis Temporal lobe necrosis Programmed cell death
AICD Anoikis Apoptosis Autophagy Intrinsic apoptosis Necroptosis Paraptosis Parthanatos Phenoptosis Pseudoapoptosis Pyroptosis Autolysis
</item 10>
=== END ITEM id=84281c4743215717 ===

=== ITEM id=90dd1e5b709059f4 ===
Gold sentences and facts:
Sentence 0:  Jan Kodeš and Margaret Court won the singles titles.
  Fact 0.0: Jan Kodeš won the singles titles.
  Fact 0.1: Margaret Court won the singles titles.
Sentence 1:  She is currently a Christian minister in Perth, Western Australia.
  Fact 1.0: A woman referred to in this sentence is currently a Christian minister.
  Fact 1.1: The Christian minister referred to in this sentence is based in Perth, Western Australia.

Retrieved items:
<item 1>
1982 Donnay Indoor Championships
The 1982 Donnay Indoor Championships was a men's tennis tournament played on indoor carpet courts in Brussels in Belgium the event was part of the 1982 Volvo
Grand Prix.

 The tournament was held from 8 March through 14 March 1982.

 Third-seeded Vitas Gerulaitis won the singles title.
</item 1>

<item 2>
1981 Pepsi Grand Slam
The 1981 Pepsi Grand Slam was a men's tennis tournament played on outdoor clay courts in Boca Raton, Florida, USA The event was part of the 1981 Volvo Grand
Prix circuit.

 It was the sixth edition of the tournament and was held from February 14 through February 15, 1981.

 Four–time winner and defending champion Björn Borg withdrew a day before the tournament began after coming down with the flu.

 He was replaced by Vitas Gerulaitis.

 John McEnroe won the singles title and $150,000 first prize money.
</item 2>

<item 3>
1970 French Open
The 1970 French Open was a tennis tournament that was held at the Stade Roland Garros in Paris in France from 25 May through 7 June 1970.

 It was the 69th edition of the French Open, the 40th to be open to foreign competitors, and the second Grand Slam of the year.

 Jan Kodeš and Margaret Court won the singles titles.
</item 3>

<item 4>
2001 Milan Indoor – Singles
Marc Rosset was the defending champion at the Milan Indoor tennis tournament but lost in the second round to Greg Rusedski.
</item 4>

<item 5>
1978 World Championship Tennis Finals
The 1978 World Championship Tennis Finals was a men's tennis tournament played on indoor carpet courts.

 It was the 8th edition of the WCT Finals and was part of the 1978 Colgate-Palmolive Grand Prix, as the World Championship Tennis and the Grand Prix circuits
were now combined.

 It was played at the Moody Coliseum in Dallas, Texas in the United States and was held from May 9 through May 14, 1978.

 Third-seeded Vitas Gerulaitis won the title and $100,000 first-prize money.
</item 5>

<item 6>
Jorge Lozano
In Davis Cup play, represented Mexico for 15 years, 1981–1995, won 12 doubles matches, and lost 12 as well.

 He lost 11 singles matches, and won 8, making his overall win / loss record at the Davis Cup 20–23.

 Lozano won his first title at Forest Hills in 1988, with his partner Todd Witsken, and won his last at Athens in 1993.

 He resides in Guadalajara, Mexico where he directs a tennis academy for kids and also coaches the men and women tennis team at the University Tec de Monterrey.

 He is currently the captain of the Mexican Davis Cup Team.
</item 6>

<item 7>
In 2009, Roger Federer won the French Open and Wimbledon, completed the Career Grand Slam, and claimed a record 15th major; he also won Masters titles in Madrid
and Cincinnati. Hicham Arazi, a Moroccan player ranked as high as No. 22, won Casablanca and reached four major quarterfinals. Swiss Marc Rosset won Olympic
singles gold in 1992, the French Open doubles title, and the 2000 AXA Cup. Nag
</item 7>

<item 8>
1972 French Open – Men's Singles
Jan Kodes was the two-time defending champion, but lost in the quarterfinals to Patrick Proisy.
</item 8>

<item 9>
Carlos Fernandes (tennis)
Carlos Fernandes (1936-) is a retired Brazilian tennis player.

 He had a good all-round game with excellent passing shots and moved fast around the court.

 Fernandes had a reputation for being a charismatic ladies man.

 He later became a coach.

 He made his Grand Slam debut at Wimbledon 1957, losing in the opening round to Jorgen Ulrich.

 At Roland Garros in 1958, Fernandes lost in round one to Pierre Darmon.

 At Wimbledon he lost in round one to Butch Buchholz.

 At 1959 French Open, Fernandes lost in round three to Jacques Brichant.At Wimbledon he lost in round two to Neale Fraser.

 At French Open 1960, Fernandes lost in round three to Bobby Wilson and at Wimbledon lost in round two to Wolfgang Stuck.

 At 1961 French Open, Fernandes achieved his best Grand Slam singles result by beating Pierre Darmon and Bob Hewitt before losing to Jan-Erik Lundquist in the
quarter finals.

 He lost in round two of Wimbledon to Wilson.

 At Roland Garros 1962, Fernandes lost to Lundquist in round two.
</item 9>

<item 10>
1996 Nottingham Open – Singles
Javier Frana was the defending champion but lost in the first round to Marc-Kevin Goellner.
</item 10>

<item 11>
Carlos Fernandes (tennis)
At Roland Garros 1962, Fernandes lost to Lundquist in round two.

 At Wimbledon he lost in round one to Neale Fraser's brother John.

 At 1963 French Open he lost in round one to Christian Duxin.

 In round one of Wimbledon he led a young Arthur Ashe by two sets to 0, but lost in five sets.

 At Wimbledon 1964 he lost in round two to Gene Scott.

 An ankle injury in 1964 took its' toll and Fernandes played less after that.

 As Open tennis arrived, Fernandes was reaching the end of his career.

 He lost in round one of 1968 French Open to Bernard Montrenaud.

 At Wimbledon he lost in round one to Mike Sangster.
</item 11>

<item 12>
The material compiles tennis results and player biographies. Sherwood Stewart and Ferdi Taygan won the 1982 French Open doubles and finished runner-up at the
Volvo Masters and U.S. Pro Indoor; Stewart later partnered others. Jorge Lozano, a Mexican doubles No. 4, won nine doubles titles, including two French Open
mixed doubles crowns, and captained Mexico’s Davis Cup team. Brazilian Carlos Fernandes reached the 1961 French Open quarterfinals. Argentine Javier Fr
</item 12>

<item 13>
At the 1976 Italian Open, Adriano Panatta and Mima Jaušovec won singles; Panatta survived 11 match points in round one. Jan Kodeš and Margaret Court won the
1970 French Open. Vitas Gerulaitis won Wimbledon doubles (1975), the 1977 Australian Open, Italian Opens (1977, 1979), and 1978 WCT Finals; he also won Brussels
(1982), Ocean City (1977
</item 13>

<item 14>
1977 Italian Open (tennis)
The 1977 Italian Open was a combined men's and women's tennis tournament that was played by men on outdoor clay courts at the Foro Italico in Rome, Italy.

 The men's tournament was part of the Colgate-Palmolive Grand Prix circuit while the women's tournament was part of the Colgate Series.

 The tournament was held from 16 May through 22 May 1977.

 The singles titles were won by eight-seeded Vitas Gerulaitis and fifth-seeded Janet Newberry who earned $21,000 and $6,000 first-prize money respectively.

 Gerulaitis competed despite being contracted to play for the Indiana Loves World Team Tennis (WTT) franchise and was fined $19,000 for failing to play Björn
Borg in the weekend of the final.
</item 14>

<item 15>
Margaret Court
Margaret Court {'1': ", '2': ", '3': ", '4': "} (née Smith; born 16 July 1942), also known as Margaret Smith Court, is a retired Australian tennis player and
former world No. 1.

 She is currently a Christian minister in Perth, Western Australia.

 In tennis, she amassed more major titles than any other player in history.
</item 15>

<item 16>
Jorge Lozano
Jorge Lozano (born 17 May 1963 in San Luis Potosí) is a retired professional tennis player from Mexico.

 He reached his highest doubles ranking of World No. 4 in August 1988.

 His highest singles ranking was World No. 51, achieved the following month.

 During his career, he won two mixed doubles titles at the French Open: in 1990 with Arantxa Sánchez, and in 1988 with Lori McNeil.

 He reached the round of 16 in singles at the 1988 US Open and also the semifinal in doubles that same year.

 Qualified twice for the Doubles Masters at the Royal Albert Hall in London and reached the semifinals in 1988.

 In his career, he won nine doubles titles, but no singles titles.

 He turned professional in 1986, and in his career, he won $U.S.739,424 in prize money.

 He was the first player to be beaten by Pete Sampras in the main draw of a Grand Slam tournament, at the French Open in 1989.
</item 16>

<item 17>
Michael Venus (tennis)
Michael Venus (born 16 October 1987) is a New Zealand professional tennis player.

 He reached a career high singles ranking of 274 in July 2011, but is much better known as a leading doubles player with a huge serve.

 His highest ranking in this discipline is 12, gained in July 2017.

 He won the final of the 2017 French Open partnering with American Ryan Harrison, and followed that with a runner-up finish in the 2017 US Open mixed doubles
with Chan Hao-ching of Chinese Taipei as his partner.
</item 17>

<item 18>
Martin Legner
Martin Legner (born December 17, 1961 in Tyrol) is a professional Austrian wheelchair tennis player who has been ranked number one for wheelchair doubles.

 Legner has won the Australian Open doubles title four times with Robin Ammerlaan since 2000, and has won eight doubles titles.

 Six of them are Australian Open Titles, the other two being French Open titles.

 He has won one French Open and one Australian Open singles title.

 He has represented his country at every Summer Paralympics since 1992, and has competed in both singles and doubles at all of those Games.

 His favorite surfaces are clay and hard court.

 As of April 7, 2007 his highest singles rank was number three.

 Also of that date, he was ranked number six for singles and doubles.

 His wheelchair is manufactured by Kronbickler.

 Legner is a fan of Bob Marley, and listens to his music aside from tennis.
</item 18>

<item 19>
Marc Rosset
Marc Rosset (born 7 November 1970) is a former professional tennis player from Switzerland who is best remembered for winning the men's singles gold medal at
the 1992 Olympic Games.

 He also won one Grand Slam doubles title at the French Open in 1992 partnering compatriot Jakob Hlasek.
</item 19>

<item 20>
1982 French Open – Men's Doubles
The Men's Doubles tournament at the 1982 French Open was held from 24 May until 6 June 1982 on the outdoor clay courts at the Stade Roland Garros in Paris,
France.

 Sherwood Stewart and Ferdi Taygan won the title, defeating Hans Gildemeister and Belus Prajoux in the final.
</item 20>
=== END ITEM id=90dd1e5b709059f4 ===

=== ITEM id=5618faa9233db9dc ===
Gold sentences and facts:
Sentence 0: All I Want for Christmas Is You , a Night of Joy and Festivity is the first concert residency by American singer Mariah Carey . Performed annually at the Beacon Theatre in Manhattan , New York , the residency began on December 15 , 2014 , and will conclude on December 22 , 2017 , after completing six legs and thirty - four shows . Billboard revealed that the six dates had sold out with a total of 16,196 tickets while grossing $1.5 million during the first leg of the residency . The main set list for the show encompassed songs from Merry Christmas and Merry Christmas II You , with additional non-holiday tracks . The show also included `` a cast of forty , including a gospel choir , a clutch of carolers , several acrobats and a hyperactive round of kid singer / dancers . ''
  Fact 0.0: 'All I Want for Christmas Is You, a Night of Joy and Festivity' is the first concert residency by American singer Mariah Carey.
  Fact 0.1: The residency is performed annually at the Beacon Theatre in Manhattan, New York.
  Fact 0.2: The residency began on December 15, 2014.
  Fact 0.3: The residency will conclude on December 22, 2017.
  Fact 0.4: The residency completes six legs and thirty-four shows.
  Fact 0.5: Billboard revealed that the six dates had sold out with a total of 16,196 tickets.
  Fact 0.6: The six dates grossed $1.5 million during the first leg of the residency.
  Fact 0.7: The main set list for the show encompassed songs from Merry Christmas and Merry Christmas II You.
  Fact 0.8: The main set list for the show included additional non-holiday tracks.
  Fact 0.9: The show included a cast of forty.
  Fact 0.10: The show's cast included a gospel choir, a clutch of carolers, several acrobats, and a hyperactive round of kid singer/dancers.

Retrieved items:
<item 1>
All I Want for Christmas Is You, a Night of Joy and Festivity
of shows 6 in 2014 8 in 2015 9 in 2016 11 in 2017 34 in total Attendance 65,195 ( 93 % ) Box office $7,335,589 Mariah Carey concert chronology The Elusive
Chanteuse Show ( 2014 ) All I Want for Christmas Is You , a Night of Joy & Festivity ( 2014 - 17 ) Number 1 to Infinity ( 2015 -- 17 ) All I Want for Christmas
Is You , a Night of Joy and Festivity is the first concert residency by American singer Mariah Carey . Performed annually at the Beacon Theatre in Manhattan ,
New York , the residency began on December 15 , 2014 , and will conclude on December 22 , 2017 , after completing six legs and thirty - four shows . Billboard
revealed that the six dates had sold out with a total of 16,196 tickets while grossing $1.5 million during the first leg of the residency .
</item 1>

<item 2>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ http://www.torontosun.com/2017/07/19/mariah-carey-brings-christmas-concert-series-to-las-vegas Jump up ^
http://windsorstar.com/news/local-news/mariah-carey-cancels-caesars-windsor-show Jump up ^
http://www.etonline.com/mariah-carey-cancels-first-shows-christmas-concert-due-respiratory-infection-91147 Jump up ^
http://www.billboard.com/articles/columns/pop/8038463/mariah-carey-cancels-shows-christmas-tour Jump up ^
http://metro.co.uk/2017/11/25/mariah-carey-cancels-more-christmas-tour-shows-for-a-few-extra-days-rest-7107422/ Jump up ^ http://www.eonline.
</item 2>

<item 3>
All I Want for Christmas Is You, a Night of Joy and Festivity
wikipedia.org/w/index.php?title=All_I_Want_for_Christmas_Is_You,_a_Night_of_Joy_and_Festivity&oldid=819618785 '' Categories : 2014 concert residencies 2015
concert residencies 2016 concert residencies 2017 concert residencies Mariah Carey concert residencies Christmas music Hidden categories : Pages using div col
with deprecated parameters Talk Contents About Wikipedia Español Bahasa Indonesia Português Edit links This page was last edited on 10 January 2018 , at 10 : 27
. Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of
Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 3>

<item 4>
All I Want for Christmas Is You, a Night of Joy and Festivity
I Am Mariah ... The Elusive Chanteuse Live albums MTV Unplugged Compilation albums # 1 's Greatest Hits The Remixes The Ballads The Essential Mariah Carey # 1
to Infinity Soundtrack albums Glitter Video albums The First Vision MTV Unplugged + 3 Here Is Mariah Carey Fantasy : Mariah Carey at Madison Square Garden
Around the World # 1 's The Adventures of Mimi Television VH1 Divas American Idol A Christmas Melody Mariah 's World Concert tours Music Box Tour Daydream World
Tour Butterfly World Tour Rainbow World Tour Charmbracelet World Tour The Adventures of Mimi Angels Advocate Tour The Elusive Chanteuse Show The Sweet Sweet
Fantasy Tour All the Hits Tour The # 1 's Tour Concert residencies Live at the Pearl All I Want for Christmas Is You , a Night of Joy and Festivity # 1 to
Infinity Fragrances M by Mariah Carey Luscious Pink Forever Companies Monarc Entertainment Butterfly MC Records Related topics Tommy Mottola Nick Cannon Lionel
Cole James Packer VH1 Divas Book Portal Retrieved from `` https://en.wikipedia.org/w/index.
</item 4>

<item 5>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ Gamboa , Glenn ( October 31 , 2014 ) . `` Mariah Carey sets holiday shows at Beacon Theatre '' . Newsday . Retrieved January 28 , 2015 . ^ Jump up to
: Farber , Jim ( December 15 , 2014 ) . `` Mariah Carey overdoes herself at wavering Beacon Theatre show : concert review '' . Daily News . New York . Retrieved
January 28 , 2015 . ^ Jump up to : Stern , Bradley ( August 18 , 2014 ) . `` Mariah Carey Announces ' The Elusive Chanteuse Show ' : See The First Tour Dates ''
. Idolator . Archived from the original on October 6 , 2017 . Retrieved October 6 , 2017 . ^ Jump up to : Brandle , Lars ( September 18 , 2014 ) . `` Mariah
Carey Announces ' Elusive Chanteuse ' Tour of Australia '' . Billboard . Archived from the original on October 6 , 2017 .
</item 5>

<item 6>
All I Want for Christmas Is You, a Night of Joy and Festivity
eonline.com/news/896163/mariah-carey-further-postpones-christmas-tour-over-health-issues Book : Merry Christmas II You ( hide ) Mariah Carey Albums Songs Awards
and nominations Singles Videography Performances Studio albums Mariah Carey Emotions Music Box Merry Christmas Daydream Butterfly Rainbow Charmbracelet The
Emancipation of Mimi E = MC2 Memoirs of an Imperfect Angel Merry Christmas II You Me . I Am Mariah ...
</item 6>

<item 7>
All I Want for Christmas Is You, a Night of Joy and Festivity
The main set list for the show encompassed songs from Merry Christmas and Merry Christmas II You , with additional non-holiday tracks . The show also included
`` a cast of forty , including a gospel choir , a clutch of carolers , several acrobats and a hyperactive round of kid singer / dancers . '' Contents ( hide ) 1
Background and development 2 Critical reception 3 Commercial performance 4 Set list 5 Residency dates 5.1 Cancelled shows 6 References Background and
development ( edit ) Mariah Carey released her fourteenth studio album , titled Me . I Am Mariah ... The Elusive Chanteuse , on May 27 , 2014 . It debuted at
number three on the Billboard 200 album chart with opening week sales of 58,000 copies in the United States , and number one on the Top R&B / Hip - Hop Albums
chart . Carey embarked on her eighth concert tour called The Elusive Chanteuse Show in October and November later that year , whereby she performed concerts
throughout East Asia , South East Asia and Australasia .
</item 7>

<item 8>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ Caramanica , Jon ( December 16 , 2014 ) . `` A Diva and a Holiday , Intertwined '' . The New York Times . Retrieved January 28 , 2015 . Jump up ^ ``
Mariah Carey kicks off Christmas extravaganza in NYC '' . Rap - Up . December 16 , 2014 . Archived from the original on October 6 , 2017 . Retrieved October 6 ,
2017 . ^ Jump up to : `` Billboard Boxscore : : Current Scores '' . Billboard . January 28 , 2015 . Archived from the original on January 28 , 2015 . ^ Jump up
to : Goodman , Jessica ( October 9 , 2015 ) . `` Mariah Carey announces second annual Christmas concert series '' . E ! News . Retrieved October 16 , 2015 .
Jump up ^ Lee , Ashley ( December 19 , 2014 ) .
</item 8>

<item 9>
All I Want for Christmas Is You, a Night of Joy and Festivity
All I Want for Christmas is You , a Night of Joy and Festivity - wikipedia All I Want for Christmas is You , a Night of Joy and Festivity Jump to : navigation ,
search All I Want for Christmas Is You , a Night of Joy and Festivity Residency by Mariah Carey Location North America Europe Venue Various Associated albums
Merry Christmas & Merry Christmas II You Start date December 15 , 2014 ( 2014 - 12 - 15 ) End date December 22 , 2017 ( 2017 - 12 - 22 ) Legs 6 No.
</item 9>

<item 10>
All I Want for Christmas Is You, a Night of Joy and Festivity
195 / 74,089 ( 93 % ) $7,335,589 Cancelled shows ( edit ) Date Venue City Country Reason 2017 November 17 , 2017 Caesars Windsor Windsor Canada `` Artist
illness '' ( Upper respiratory infection ) November 18 , 2017 Chicago Theatre Chicago United States November 20 , 2017 Sands Bethlehem Event Center Bethlehem
November 21 , 2017 Seneca Niagara Events Center Niagara Falls November 22 , 2017 Hard Rock Rocksino Northfield Park Cleveland November 24 , 2017 MGM National
Harbor Washington , D.C. November 25 , 2017 Borgata Hotel Casino & Spa Atlantic City November 28 , 2017 Beacon Theatre New York City December 1 , 2017
References ( edit ) Jump up ^ Lopez , Francisco ( October 31 , 2014 ) . `` Mariah Carey 's ' All I Want For Christmas Is You ' performance at the Beacon NYC ''
. AXS.com . Retrieved January 28 , 2015 . Jump up ^ Gamboa , Glenn ( October 31 , 2014 ) .
</item 10>
=== END ITEM id=5618faa9233db9dc ===

=== ITEM id=ea80cf96d5cbfea5 ===
Gold sentences and facts:
Sentence 0: Loyalists were American colonists who remained loyal to the British Crown during the American Revolutionary War . At the time they were often called Tories , Royalists , or King 's Men . They were opposed by the Patriots , those who supported the revolution and called them `` persons inimical to the liberties of America '' . Prominent Loyalists repeatedly assured the British government that many thousands of loyalists would spring to arms and fight for the crown . The British government acted in expectation of that , especially in the southern campaigns in 1780 - 81 . In practice , the number of loyalists in military service was far lower than expected . Across the colonies , Patriots watched suspected Loyalists very closely , and would not tolerate any organized Loyalist opposition . Many outspoken or militarily active loyalists were forced to flee , especially to their stronghold of New York City . William Franklin , the royal governor of New Jersey and son of Patriot leader Benjamin Franklin , became the leader of the Loyalists after his release from a Patriot prison in 1778 . He worked to build Loyalist military units to fight in the war , but the number of volunteers was much fewer than London expected .
  Fact 0.0: Loyalists were American colonists who remained loyal to the British Crown during the American Revolutionary War.
  Fact 0.1: Loyalists were called Tories, Royalists, or King's Men at the time.
  Fact 0.2: Loyalists were opposed by the Patriots.
  Fact 0.3: The Patriots were those who supported the revolution.
  Fact 0.4: The Patriots called the Loyalists "persons inimical to the liberties of America."
  Fact 0.5: Prominent Loyalists repeatedly assured the British government that many thousands of loyalists would spring to arms and fight for the Crown.
  Fact 0.6: The British government acted in expectation of that, especially in the southern campaigns in 1780-81.
  Fact 0.7: In practice, the number of loyalists in military service was far lower than expected.
  Fact 0.8: Patriots watched suspected Loyalists very closely across the colonies.
  Fact 0.9: Patriots would not tolerate any organized Loyalist opposition.
  Fact 0.10: Many outspoken or militarily active loyalists were forced to flee.
  Fact 0.11: Loyalists fled especially to their stronghold of New York City.
  Fact 0.12: William Franklin was the royal governor of New Jersey.
  Fact 0.13: William Franklin was the son of Patriot leader Benjamin Franklin.
  Fact 0.14: William Franklin became the leader of the Loyalists after his release from a Patriot prison in 1778.
  Fact 0.15: William Franklin worked to build Loyalist military units to fight in the war.
  Fact 0.16: The number of volunteers for William Franklin's Loyalist military units was much fewer than London expected.

Retrieved items:
<item 1>
Loyalist (American Revolution)
Approximately half the colonists of European ancestry tried to avoid involvement in the struggle -- some of them deliberate pacifists , others recent immigrants
, and many more simple apolitical folk . The patriots received active support from perhaps 40 to 45 percent of the white populace , and at most no more than a
bare majority . A jury finding from Kentucky County , Virginia in July 1780 , confiscating lands of two men adjudged to be British subject . Daniel Boone was
listed as a member of the jury . Before Calhoon 's work , estimates of the Loyalist share of the population were somewhat higher , at about one - third , but
these estimates are now rejected as too high by most scholars . In 1968 historian Paul H. Smith estimated there were about 400,000 Loyalists , or 16 % of the
white population of 2.25 million in 1780 .
</item 1>

<item 2>
Loyalist (American Revolution)
George Washington 's Mount Vernon . Jump up ^ `` The Loyalists '' . Jump up ^ Calhoun ( 1973 ) Jump up ^ Georgia Encyclopædia . Jump up ^ Robert M. Calhoon , in
' A companion to the American Revolution ' , ( 2000 ) ; p 235 . Jump up ^ John Adams has sometimes been cited as having claimed , in an 1813 letter , that one -
third of Americans supported the revolution and one - third were against . However , the passage in question actually refers to the French Revolution of 1789 .
Robert D. Marcus ( 1971 ) . The American Scene : Varieties of American History . p. 147 . See also `` Only 1 / 3 of Americans Supported the American Revolution
? '' , by William Marina . 6 - 28 - 2004 . Retrieved on July 14 , 2008 . Jump up ^ Ray Raphael ( 2012 ) . A People 's History of the American Revolution . The
New Press . p. 393 .
</item 2>

<item 3>
Loyalist (American Revolution)
They felt themselves to be weak or threatened within American society and in need of an outside defender such as the British Crown and Parliament . They had
been promised freedom from slavery by the British . They felt that being a part of the British Empire was crucial in terms of commerce and their business
operations . Loyalism and military operations ( edit ) See also : Loyalists fighting in the American Revolution In the opening months of the Revolutionary War ,
the Patriots laid siege to Boston , where most of the British forces were stationed . Elsewhere there were few British troops and the Patriots seized control of
all levels of government , as well as supplies of arms and gunpowder . These actions were not without resistance . Especially in New York , New Jersey , and
parts of North and South Carolina , there was considerable ambivalence about the Patriot cause . Vocal Loyalists , often with the encouragement and assistance
of royal governors , recruited people to their side . In the South Carolina backcountry Loyalist recruitment oustripped that of Patriots .
</item 3>

<item 4>
Loyalist (American Revolution)
Historian Robert Middlekauff summarized scholarly research on the nature of Loyalist support as follows : The largest number of loyalists were found in the
middle colonies : many tenant farmers of New York supported the king , for example , as did many of the Dutch in the colony and in New Jersey . The Germans in
Pennsylvania tried to stay out of the Revolution , just as many Quakers did , and when that failed , clung to the familiar connection rather than embrace the
new . Highland Scots in the Carolinas , a fair number of Anglican clergy and their parishioners in Connecticut and New York , a few Presbyterians in the
southern colonies , and a large number of the Iroquois Indians stayed loyal to the king . Johnson Hall , seat of Sir John Johnson in the Mohawk Valley New York
City and Long Island were the British military and political base of operations in North America from 1776 to 1783 and had a large concentration of Loyalists ,
many of whom were refugees from other states . According to Calhoon , Loyalists tended to be older and wealthier , but there were also many Loyalists of humble
means .
</item 4>

<item 5>
Loyalist (American Revolution)
1778 ) , led a band of Tories , commissioned by Lord Dunmore , who upon capture was executed John Randolph ( 1727 -- 1784 ) , King 's Attorney for Virginia Anna
Rawle , a women loyalist who used letter - diaries to spy and transfer information about Rebels in PA to loyalist in New York James Rivington 1734 - 1802
Loyalist editor of Rivington Gazette and a Patriot Spy Colonel Beverley Robinson ( 1723 -- 1792 ) , of New York , Loyal American Regiment Lieutenant - Colonel
Robert Rogers ( 1731 -- 1795 ) , commander of Rogers ' Rangers / Queen 's Rangers to 1777 ( now The Queen 's York Rangers ( 1st American Regiment ) ( RCAC ) ) ,
innovator of ranging tactics Peggy Shippen ( 1760 -- 1804 ) , Philadelphia socialite and second wife of Benedict Arnold John Graves Simcoe ( 1752 -- 1806 ) ,
commander of Queen 's Rangers from 1777 ( now The Queen 's York Rangers ( 1st American Regiment ) ( RCAC ) ,
</item 5>

<item 6>
Loyalist (American Revolution)
They were alienated when the Patriots resorted to violence , such as burning houses and tarring and feathering . They wanted to take a middle - of - the road
position and were angry when forced by the Patriots to declare their opposition . They had a long - standing sentimental attachment to Britain ( often with
business and family links ) . They were procrastinators who realized that independence was bound to come someday , but wanted to postpone the moment . They were
cautious and afraid that chaos and mob rule would result . Some were pessimists who lacked the confidence in the future displayed by the Patriots . Others
recalled the dreadful experiences of many Jacobite rebels after the failure of the last Jacobite rebellion as recently as 1745 who often lost their lands when
the Hanoverian government won . Other motives of the Loyalists included : They felt a need for order and believed that Parliament was the legitimate authority .
In New York , powerful families had assembled colony - wide coalitions of supporters , Men long associated with the De Lancey faction went along when its
leadership decided to support the crown .
</item 6>

<item 7>
Loyalist (American Revolution)
Most of the English - speaking settlers had arrived following the British conquest of Canada in 1759 -- 1760 , and were unlikely to support separation from
Britain . The older British colonies , Newfoundland and Nova Scotia ( including what is now New Brunswick ) also remained loyal and contributed military forces
in support of the Crown . In late 1775 the Continental Army sent a force into Quebec , led by General Richard Montgomery and Colonel Benedict Arnold , with the
goal of convincing the residents of Quebec to join the Revolution . Although only a minority of Canadians openly expressed loyalty to King George , about 1,500
militia fought for the King in the Siege of Fort St. Jean . In the region south of Montreal that was occupied by the Continentals , some inhabitants supported
the rebellion and raised two regiments to join the Patriot forces . In Nova Scotia , there were many Yankee settlers originally from New England , and they
generally supported the principles of the revolution . This element was declining in relative numbers and influence due to an influx of recent immigration from
the British isles , and they remained neutral during the war , and the influx was greatest in Halifax .
</item 7>

<item 8>
Loyalist (American Revolution)
Benjamin Franklin to Baron Francis Maseres , June 26 , 1785 ( Opinion of Benjamin Franklin on persons who called themselves `` Loyalists '' , whom he judged
better called `` Royalists '' ) Bibliography of the Loyalist Participation in the American Revolution compiled by the United States Army Center of Military
History `` Black Loyalists : Our History , Our People '' Haldimand Collection The main source for historians in the study of the settlement of the American
Loyalists in Canada . More than 20,000 letters and documents , now fully indexed , and free on the Web . James Chalmers and `` Plain Truth '' ( A Loyalist
Answers Thomas Paine ) The Loyalist Declaration of Independence published in The Royal Gazette , ( New York ) on November 17 , 1781 ( Transcription provided by
Bruce Wallace and posted on The On - Line Institute for Advanced Loyalist Studies . )
</item 8>

<item 9>
Loyalist (American Revolution)
This took a heavy toll , putting many of them out of action for some time . There was a slave by the name of Boston King who joined the Loyalists and wound up
catching smallpox . Boston King and other soldiers who were sick were relocated to a different part of the camp so that they did not contaminate the healthy
soldiers . The survivors joined other British units and continued to serve throughout the war . Black colonials were often the first to come forward to
volunteer and a total of 12,000 African Americans served with the British from 1775 to 1783 . This factor had the effect of forcing the rebels to also offer
freedom to those who would serve in the Continental Army ; however , such promises were often reneged upon by both sides . Americans who gained their freedom by
fighting for the British became known as Black Loyalists . The British honored the pledge of freedom in New York City through the efforts of General Guy
Carleton who recorded the names of African Americans who had supported the British in a document called the Book of Negroes which granted freedom to slaves who
had escaped and assisted the British .
</item 9>

<item 10>
Loyalist (American Revolution)
David Farnsworth ( d . 1778 ) , British agent hanged for his participation in a plot to undermine the American economy by distributing counterfeit currency
Elizabeth Graeme Fergusson , female Loyalist who wrote poems lamenting her husband 's desertion of her . These poems shared the grief that she and other women
left behind were feeling . William Franklin ( ca . 1730 -- 1813 ) , Governor of New Jersey , son of Benjamin Franklin Rebecca Franks ( 1760 -- 1823 ) ,
prominent member of Loyalist society in Philadelphia , Pennsylvania during the American Revolution Shaddrick Furman , a Virginia free black , was a guide and
information source for British troops . Upon his capture by Patriots , he was beaten and blinded . He received a pension of £ 18 per year for life from the
Loyalist Claims Commission .
</item 10>
=== END ITEM id=ea80cf96d5cbfea5 ===
