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

=== ITEM id=ad34dbcfeb8b4a06 ===
Gold sentences and facts:
Sentence 0: Warrel Dane (born March 7, 1969) is the lead singer of the American power metal band Sanctuary.
  Fact 0.0: Warrel Dane was born on March 7, 1969.
  Fact 0.1: Warrel Dane is the lead singer of the band Sanctuary.
  Fact 0.2: Sanctuary is an American power metal band.
Sentence 1: Roy Sætre Khantatat (born March 12, 1970), is a Norwegian singer-songwriter.
  Fact 1.0: Roy Sætre Khantatat was born on March 12, 1970.
  Fact 1.1: Roy Sætre Khantatat is a Norwegian singer-songwriter.

Retrieved items:
<item 1>
Dan Ouellette
Dan Ouellette is an American artist, illustrator, director, author and production designer.

 He began drawing as a child inspired by Escher, Dalí and Moebius.

 His drawings usually begin with very rough sketches and are intended to capture a moment of tension or eroticism.

 His art pushes his audience into areas where people feel less than comfortable, stating that the "US which is so puritanical, our bodies are usually a great
source of anxiety and fear".

 As a production designer, he has designed over fifteen independent feature films in the past decade as well as numerous commercials and music videos.

 He is best known as the director for the music videos "Blue" and "Looking Glass" by The Birthday Massacre, receiving over 4 million combined views on YouTube,
and has directed music videos for the industrial band Android Lust.

 He has done production design for many films over the years including "Chasing Sleep" starring Jeff Daniels.

 Dan's artwork is strongly themed around surrealism and mostly done in pencil.

 As an artist he has exhibited widely.

 He has been published in numerous anthology art books including "Bio-Mannerism" which also features work by H.R.
</item 1>

<item 2>
Dreaming Neon Black
Dreaming Neon Black is the third full-length album released by Seattle progressive metal band Nevermore, and was released through Century Media in 1999.

 Unlike its predecessor, "The Politics of Ecstasy", this album is very emotional and contains many slower, ballad-type songs.

 It is also notable that "Dreaming Neon Black" is a concept album of sorts.

 According to Nevermore's lead singer, Warrel Dane, "it's a very simple story about a man who slowly goes insane after losing a woman that he was very close to.

 Progressive levels of insanity are expressed in the songs, he goes through phases of denial and self-blame, blaming God, then denouncing God.

 The ending is a little...tragic, a little depressing.

 Shakesperian.

 Everybody dies, it's all happy."

, which may be based on an event in the life of Dane.

 Supposedly, his old girlfriend left him when she joined a religious cult and was never heard from again, and he began having nightmares of her crying out to
him as she drowned.

 This has been confirmed by Warrel himself in an older interview.
</item 2>

<item 3>
Terry Kath
Terry Alan Kath (January 31, 1946 – January 23, 1978) was an American musician and songwriter, best known as the original guitarist, one of the lead singers and
founding members of the rock band Chicago.

 He has been praised by the band for his guitar skills and Ray Charles-influenced vocal style.
</item 3>

<item 4>
Gaahl
Kristian Eivind Espedal (born 7 August 1975), better known by his stage name Gaahl, is a Norwegian vocalist and artist.

 He is best known as the former frontman of Norwegian black metal band Gorgoroth.

 He is also the founder and frontman of Trelldom and Gaahlskagg.

 Since leaving Gorgoroth he has been involved with God Seed, Wardruna, and Gaahls Wyrd.

 He was the focus of the documentary "True Norwegian Black Metal" and also appeared in the film "Flukt".
</item 4>

<item 5>
The entries cover diverse rock and metal releases, bands, and songs. Highlights include Bad Brains’ acclaimed, genre-blending *I Against I* (1986); Patty
Griffin’s *Impossible Dream* (2004); and Elysia Crampton’s collaborative *Demon City* (2016). Mastodon’s *Leviathan* draws on *Moby-Dick*. Several entries focus
on Nevermore, Sanctuary, and Warrel Dane, including *Dreaming Neon Black*, *
</item 5>

<item 6>
Dreaming Neon Black
This has been confirmed by Warrel himself in an older interview.

 The spoken word samples from the tracks "Ophidian" and "Forever" are from the Clive Barker movie, "Lord of Illusions".
</item 6>

<item 7>
The Year of the Voyager
The Year Of The Voyager is a double DVD/CD released by Nevermore.

 It was released in Europe on October 20, 2008 and in North America on November 25, 2008 via Century Media.

 The set covers the "This Godless Endeavor" touring cycle, starting with live footage from the U.S. Gigantour 2005, the Metal Mania festival 2006 in Poland, the
Wacken Open Air festival in 2006 in Germany and the main DVD show recorded at the Zeche in Bochum, Germany.

 Bonus material includes two songs from Century Media USA 10th Anniversary Party 2001, all promo videos and an interview with singer Warrel Dane which was
recorded at the Roax Film Studios in Berlin in the spring of 2008.
</item 7>

<item 8>
Nevermore (album)
Nevermore is the eponymous debut studio album by American heavy metal band Nevermore, released on February 14, 1995 by Century Media Records.

 It was singer Warrel Dane and bassist Jim Sheppard's first release after departing from their previous band, Sanctuary, in 1994.

 Having recruited drummer Van Williams and former Sanctuary touring guitarist Jeff Loomis, they formed the band Nevermore and began anew.
</item 8>

<item 9>
Profiles span musicians across jazz, rock, metal, electronic, gospel, and pop. Robert Glasper has three Grammys; Carlos Santana, ten Grammys and a landmark
Latin-rock fusion career. Daron Malakian (System of a Down), Gaahl (Gorgoroth), Roy Khan (Kamelot), Toshi (X Japan), and Rivermaya’s former guitarist Perfecto
de Castro are noted rock figures. Relient K’s Matt Thiessen, electronic artists Greg Davis and
</item 9>

<item 10>
Roy Khan
Roy Sætre Khantatat (born March 12, 1970), is a Norwegian singer-songwriter.

 Commonly known as Roy Khan or simply Khan, he was the lead vocalist for the symphonic power metal band Kamelot from 1997 to his departure in 2011.

 He co-wrote most of Kamelot's songs with the band's guitarist and founder Thomas Youngblood during his tenure.

 Prior to joining Kamelot, Khan was lead singer for the Norwegian progressive metal band Conception from 1991 until 1997 when they disbanded.
</item 10>

<item 11>
Warrel Dane
Warrel Dane (born March 7, 1969) is the lead singer of the American power metal band Sanctuary.

 He is also known as the former lead singer of currently inactive progressive metal band Nevermore.

 He is a natural baritone, though he was known for his high-pitched vocals with Serpent's Knight and on the first two Sanctuary albums.

 Later in his career, Dane became more notable for his distinctively deep, dramatic voice.
</item 11>

<item 12>
Jason White (musician)
Jason White (born November 11, 1973) is an American musician, best known as the current touring guitarist for the American punk rock band Green Day.

 He has played as a touring member of Green Day since 1999.

 However, in 2012, he was promoted to being an official member of the band before demoting himself back to his touring guitarist role in 2016.

 He is also the guitarist/vocalist for the Californian punk band Pinhead Gunpowder, lead guitarist/lead vocalist for California, and co-founder of Adeline
Records alongside Billie Joe Armstrong.
</item 12>

<item 13>
Scott Weiland
Scott Richard Weiland ( ; born Scott Richard Kline; October 27, 1967 – December 3, 2015) was an American musician, singer and songwriter.

 During a career spanning three decades, Weiland was best known as the lead singer of the band Stone Temple Pilots from 1989 to 2002 and 2008 to 2013.

 He was also a member of supergroup Velvet Revolver from 2003 to 2008 and recorded one album with another supergroup, Art of Anarchy.

 He established himself as a solo artist as well, releasing three studio albums, two cover albums, and collaborations with several other musicians throughout
his career.
</item 13>

<item 14>
John Warhola
John Warhola (May 31, 1925 – December 24, 2010) played a pivotal role in maintaining the legacy of his younger brother, pop artist Andy Warhol, assigned
responsibility by their father on his deathbed to ensure that Andy attended college and serving as a trustee of the Andy Warhol Foundation for the Visual Arts
after his brother's death in 1987.

 Warhola oversaw the establishment of The Andy Warhol Museum in Pittsburgh and the Andy Warhol Museum of Modern Art in Medzilaborce, Slovakia.
</item 14>

<item 15>
Peter Wichers
Peter Wichers is best known as one of the founding members of Swedish melodic death metal band, Soilwork.

 From 1995 until late 2005, when he announced his departure from the band, he was known as the lead guitarist and also a songwriter, especially on their
"Stabbing the Drama" album., He rejoined Soilwork in 2008 and played on 2010s The Panic Broadcast and in June 2012 he quit Soilwork for the second time.

 After leaving Soilwork, he filled in for Adam Dutkiewicz when he was injured on Killswitch Engage's European tour.

 More recently, he has collaborated with singers from across the melodic death metal genre including Anders Fridén, former band mate Björn "Speed" Strid and
John Bush (vocalist of Anthrax) to make a CD much in the same style as "Roadrunner United", entitled "Nuclear Blast All-Stars".

 He also co-wrote Warrel Dane's solo record "Praises to the War Machine".
</item 15>

<item 16>
Nevermore
Nevermore is an American progressive metal band from Seattle, Washington, United States.

 Formed in 1991, they are known to incorporate elements from various styles such as power metal, modern hard rock, classic heavy metal and technical thrash
metal.

 The band has been on hiatus since 2011, due to personal issues between the band members.

 In April 2015, lead singer Warrel Dane confirmed that Nevermore has not disbanded, and there is a possibility for them to continue in the next two years with
another album.
</item 16>

<item 17>
Profiles span hip-hop, pop, rock and electronic music. Method Man is a Wu-Tang Clan rapper and Grammy winner; Mick is a celebrity DJ and entrepreneur; eLDee is
a former Nigerian rapper turned IT consultant; Lil Ru is a South Carolina rapper; J. Cole is a rapper-producer. Others include producers Illmind, Danja, Zach
Crowell and Raleigh Moncrief; performers Luther Campbell, Dappy, Zhu and Daron Jones; and DJ Lance Rock. Albums
</item 17>

<item 18>
Praises to the War Machine
Praises to the War Machine is the debut and only solo release/album by heavy metal vocalist Warrel Dane from Nevermore, released on April 25, 2008.

 The album was produced by Peter Wichers, who was tapped by Dane to work on the album while Wichers was still a member of Soilwork.

 After leaving that band in 2007, Wichers co-wrote the album with Dane and played on eight of its tracks.

 Soilwork drummer Dirk Verbeuren and former Himsa guitarist Matt Wicklund also played on the album.

 Nevermore guitarist Jeff Loomis and the band's touring guitarist at the time Chris Broderick make guest appearances, along with James Murphy, who had performed
on the Nevermore album "This Godless Endeavor".

 "Praises to the War Machine" includes two cover songs, The Sisters of Mercy's "Lucretia My Reflection" and "Patterns" by Paul Simon.

 Dane had previously covered a Simon song on Nevermore's album "Dead Heart in a Dead World".
</item 18>

<item 19>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 19>

<item 20>
Sanctuary (band)
Sanctuary is an American heavy metal band founded in Seattle in 1985.

 They split up in 1992, but reformed 18 years later.

 The band consists of Warrel Dane (vocals), Lenny Rutledge (guitar), Nick Cordle (guitar), George Hernandez (bass), and Dave Budbill (drums).

 To date, they have released four studio albums and one live EP.
</item 20>
=== END ITEM id=ad34dbcfeb8b4a06 ===

=== ITEM id=77fa75afa5788cce ===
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
E. Disney Walt Disney Don Hahn Jeffrey Katzenberg John Lasseter Peter Schneider Thomas Schumacher David Stainton Disney 's Nine Old Men Les Clark Marc Davis
Ollie Johnston Milt Kahl Ward Kimball Eric Larson John Lounsbery Wolfgang Reitherman Frank Thomas Related topics History Disney animators ' strike Disney
Renaissance Methods and technologies 12 basic principles of animation Computer Animation Production System Disney Animation : The Illusion of Life Multiplane
camera Documentaries Frank and Ollie ( 1995 ) The Sweatbox ( 2001 ) Dream On Silly Dreamer ( 2005 ) Waking Sleeping Beauty ( 2009 ) Other Disney animation units
Disney Television Animation DisneyToon Studios ( WDAS unit ) Lucasfilm Animation Marvel Animation Pixar Animation Studios Circle 7 ( defunct ) Miscellaneous
Alice Comedies Laugh - O - Gram Studio List of Disney animated shorts List of Disney theatrical animated features unproduced Oswald the Lucky Rabbit Mickey
Mouse ( film series ) Silly Symphonies Once Upon a Time Saturn Award for Best Fantasy Film The Golden Voyage of Sinbad ( 1973 ) Doc Savage : The Man of Bronze (
1974 / 75 ) The Holes ( 1976 ) Oh ,
</item 1>

<item 2>
Disney's Art of Animation Resort
TheDailyDisney.com . Retrieved June 6 , 2010 . ^ Jump up to : `` More details on Disney 's Art of Animation Resort '' . TheDisneyBlog.com . Retrieved June 10 ,
2010 . Jump up ^ `` Disney 's Art of Animation Resort Unveiled `` Disney Parks Blog '' . Disneyparks.disney.go.com . May 12 , 2010 . Retrieved June 6 , 2010 .
Jump up ^ `` First look at new Art of Animation Resort concept art and rooms shown at Destination D: Walt Disney World '' . Inside the Magic . External links (
edit ) Official website Art of Animation Photo Gallery at HanBan Photos Walt Disney World Resorts Location Deluxe Moderate Value Deluxe Villa / Disney Vacation
Club Magic Kingdom Resort Area Disney 's Contemporary Resort Disney 's Grand Floridian Resort & Spa Disney 's Polynesian Village Resort Disney 's Wilderness
Lodge None None Bay Lake Tower at Disney 's Contemporary Resort Disney 's Polynesian Villas & Bungalows The Villas at Disney 's Grand Floridian Resort & Spa
Boulder Ridge Villas at Disney 's Wilderness Lodge Copper Creek Villas &
</item 2>

<item 3>
Disney's Art of Animation Resort
Resort buildings are themed with the movie 's characters , including Lightning McQueen , Sally , Mater , and Luigi and Guido . The second section of the resort
opened on June 18 , 2012 . The Lion King : The Lion King section of the resort features a `` natural '' setting , such as that found in the wild . The third
section of the resort opened its doors on August 10 , 2012 . The Little Mermaid : The Little Mermaid section of the resort is themed with 600 cutout objects on
resort balconies. `` Under the Sea '' decorations are incorporated throughout the section . This section of the resort has exterior walkways , where the other
sections have enclosed interior walkways between the rooms . ( This section uses a couple of buildings that were originally built for Pop Century 's ``
Legendary Years '' section before construction halted , which left them unfinished for years . ) It opened on September 15 , 2012 , as the fourth and final
section of the resort . Dining and shopping ( edit ) Landscape of Flavors - a food court selling American cuisine and deli style market items .
</item 3>

<item 4>
The Nightmare Before Christmas
The release included an audio commentary by Selick and cinematographer Pete Kozachik , a 28 - minute making - of documentary , a gallery of concept art ,
storyboards , test footage and deleted scenes . Burton 's Vincent and Frankenweenie were also included . Both DVDs were non-anamorphic widescreen releases .
Walt Disney Studios Home Entertainment released the film on DVD again ( this time with an anamorphic transfer ) and on Blu - ray Disc ( for the first time ) on
August 26 , 2008 as a two - disc digitally remastered `` collector 's edition '' , but still containing the same special features . Walt Disney Studios Home
Entertainment released The Nightmare Before Christmas on Blu - ray 3D on August 30 , 2011 . The release included a Blu - ray 3D disc , Blu - ray Disc and a DVD
that includes both a DVD and digital copy of the film . Marketing ( edit ) Disney has undertaken an extensive marketing campaign of these characters across many
media . Since 2001 , Disneyland has held a seasonal Nightmare Before Christmas theme for its Haunted Mansion Holiday attraction .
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
Alice in Wonderland (1951 film)
Theme parks ( edit ) Alice at Disneyland , 2012 . Costumed versions of Alice , The Mad Hatter , The White Rabbit , The Queen of Hearts , Tweedledum , and
Tweedledee make regular appearances at the Disney theme parks and resorts , and other characters from the film ( including the Walrus and the March Hare ) have
featured in the theme parks . More famously , all five Disneyland - style theme parks feature Mad Tea Party , a teacups ride based on Disney 's adaptation of
Alice in Wonderland . Alice in Wonderland is also frequently featured in many parades and shows in the Disney Theme Parks , including The Main Street Electrical
Parade , SpectroMagic , Fantasmic ! , Dreamlights , The Move It ! Shake It ! Celebrate It ! Street Party and Walt Disney 's Parade of Dreams . Disneyland
contains a dark ride based on the film in addition to the teacups , and Disneyland Paris also contains a hedge maze called Alice 's Curious Labyrinth , which
takes its inspiration from the film .
</item 6>

<item 7>
Alice in Wonderland (1951 film)
( 1995 ) The Hunchback of Notre Dame ( 1996 ) Hercules ( 1997 ) Mulan ( 1998 ) Tarzan ( 1999 ) Fantasia 2000 ( 1999 ) Dinosaur ( 2000 ) The Emperor 's New
Groove ( 2000 ) Atlantis : The Lost Empire ( 2001 ) Lilo & Stitch ( 2002 ) Treasure Planet ( 2002 ) Brother Bear ( 2003 ) Home on the Range ( 2004 ) Chicken
Little ( 2005 ) Meet the Robinsons ( 2007 ) Bolt ( 2008 ) The Princess and the Frog ( 2009 ) Tangled ( 2010 ) Winnie the Pooh ( 2011 ) Wreck - It Ralph ( 2012 )
Frozen ( 2013 ) Big Hero 6 ( 2014 ) Zootopia ( 2016 ) Moana ( 2016 ) Upcoming films Ralph Breaks the Internet : Wreck - It Ralph 2 ( 2018 ) Frozen 2 ( 2019 )
Associated productions The Reluctant Dragon ( 1941 ) Victory Through Air Power ( 1943
</item 7>

<item 8>
Alice in Wonderland (1951 film)
Disney was not surprised by the critical reception to Alice in Wonderland -- his version of Alice was intended for large family audiences , not literary critics
-- but despite all the long years of thought and effort , the film met with a lukewarm response at the box office and was a sharp disappointment in its initial
release , earning an estimated $2.4 million at the US box office in 1951 . Though not an outright disaster , the film was never re-released theatrically in
Disney 's lifetime , airing instead every so often on network television . In fact , Alice in Wonderland aired as the second episode of Walt Disney 's
Disneyland TV series on ABC in 1954 , in a severely edited version cut down to less than an hour . In The Disney Films , Leonard Maltin relates animator Ward
Kimball felt the film failed because `` it suffered from too many cooks -- directors . Here was a case of five directors each trying to top the other guy and
make his sequence the biggest and craziest in the show . This had a self - canceling effect on the final product . ''
</item 8>

<item 9>
Coco (2017 film)
The Verge . Retrieved 17 December 2017 . Jump up ^ Taylor , Drew ( August 15 , 2015 ) . `` Meet the Newest Disney Pixar Marvel , Coco '' . Disney Insider .
Archived from the original on August 17 , 2015 . Retrieved November 6 , 2017 . Jump up ^ Debruge , Peter ( June 16 , 2017 ) . `` Pixar Shares ' Coco ' Secrets
at Annecy Animation Festival '' . Variety . Retrieved July 20 , 2017 . Jump up ^ Berman , Rachel ( April 13 , 2016 ) . `` Lee Unkrich Confirms That Animation
Has Officially Started on Coco ! '' . Archived from the original on May 6 , 2016 . ^ Jump up to : Y . Rodriguez , Cindy ( May 11 , 2013 ) . `` Day of the Dead
trademark request draws backlash for Disney '' . CNN . Archived from the original on November 20 , 2015 . Retrieved September 12 , 2015 .
</item 9>

<item 10>
Alice in Wonderland (1951 film)
( 2007 ) People Executives Edwin Catmull Roy Conli Roy E. Disney Walt Disney Don Hahn Jeffrey Katzenberg John Lasseter Peter Schneider Thomas Schumacher David
Stainton Disney 's Nine Old Men Les Clark Marc Davis Ollie Johnston Milt Kahl Ward Kimball Eric Larson John Lounsbery Wolfgang Reitherman Frank Thomas Related
topics History Disney animators ' strike Disney Renaissance Methods and technologies 12 basic principles of animation Computer Animation Production System
Disney Animation : The Illusion of Life Multiplane camera Documentaries Frank and Ollie ( 1995 ) The Sweatbox ( 2001 ) Dream On Silly Dreamer ( 2005 ) Waking
Sleeping Beauty ( 2009 ) Other Disney animation units Disney Television Animation DisneyToon Studios ( WDAS unit ) Lucasfilm Animation Marvel Animation Pixar
Animation Studios Circle 7 ( defunct ) Miscellaneous Alice Comedies Laugh - O - Gram Studio List of Disney animated shorts List of Disney theatrical animated
features unproduced Oswald the Lucky Rabbit Mickey Mouse ( film series ) Silly Symphonies Once Upon a Time GND : 4478992 - 0 Retrieved from ``
https://en.wikipedia.
</item 10>

<item 11>
The Nightmare Before Christmas
1988 ) The Little Mermaid ( 1989 ) The Rescuers Down Under ( 1990 ) Beauty and the Beast ( 1991 ) Aladdin ( 1992 ) The Lion King ( 1994 ) Pocahontas ( 1995 )
The Hunchback of Notre Dame ( 1996 ) Hercules ( 1997 ) Mulan ( 1998 ) Tarzan ( 1999 ) Fantasia 2000 ( 1999 ) Dinosaur ( 2000 ) The Emperor 's New Groove ( 2000
) Atlantis : The Lost Empire ( 2001 ) Lilo & Stitch ( 2002 ) Treasure Planet ( 2002 ) Brother Bear ( 2003 ) Home on the Range ( 2004 ) Chicken Little ( 2005 )
Meet the Robinsons ( 2007 ) Bolt ( 2008 ) The Princess and the Frog ( 2009 ) Tangled ( 2010 ) Winnie the Pooh ( 2011 ) Wreck - It Ralph ( 2012 ) Frozen ( 2013 )
Big Hero 6 ( 2014 ) Zootopia ( 2016 ) Moana ( 2016 )
</item 11>

<item 12>
Disney's Art of Animation Resort
Theming ( edit ) The resort is designed `` with families in mind . '' It features four of Disney 's popular character themes : Cars , Finding Nemo , The Lion
King , and The Little Mermaid . Much like the other Disney Value Resorts , giant versions of various items are built around the hotel on each of the ten wings ,
such as a 35 - foot ( 11 m ) model of King Triton . In total , there are 1,984 rooms. of which 1,120 are family suites capable of housing up to six people ,
featuring living rooms and bedrooms . The remaining 864 sport the standard value layout . The resort has a total of ten buildings , as well as three themed
pools . Finding Nemo : The Finding Nemo section of the resort is themed with the ocean setting featured in the film , with underwater plant and animal
decorations throughout the buildings . This is the first area of the resort , which opened on May 31 , 2012 . Cars : The Cars section of the resort is themed
like the Cozy Cone Motel that has featured in the film .
</item 12>

<item 13>
Alice in Wonderland (1951 film)
( 1985 ) The Great Mouse Detective ( 1986 ) Oliver & Company ( 1988 ) The Little Mermaid ( 1989 ) The Rescuers Down Under ( 1990 ) Beauty and the Beast ( 1991 )
Aladdin ( 1992 ) The Lion King ( 1994 ) Pocahontas ( 1995 ) The Hunchback of Notre Dame ( 1996 ) Hercules ( 1997 ) Mulan ( 1998 ) Tarzan ( 1999 ) Fantasia 2000
( 1999 ) Dinosaur ( 2000 ) The Emperor 's New Groove ( 2000 ) Atlantis : The Lost Empire ( 2001 ) Lilo & Stitch ( 2002 ) Treasure Planet ( 2002 ) Brother Bear (
2003 ) Home on the Range ( 2004 ) Chicken Little ( 2005 ) Meet the Robinsons ( 2007 ) Bolt ( 2008 ) The Princess and the Frog ( 2009 ) Tangled ( 2010 ) Winnie
the Pooh ( 2011 ) Wreck - It Ralph ( 2012 ) Frozen ( 2013 ) Big Hero
</item 13>

<item 14>
Disney's Art of Animation Resort
The Generation Gap Bridge would have connected both halves of the resort . Originally , the land the Art of Animation Resort occupies was planned to be part of
Disney 's Pop Century Resort as part of the `` Legendary Years '' section . Several buildings were constructed for these plans , some even to the point of
adding decorative details . While one - half of Pop Century ( the `` Classic Years '' ) opened in 2003 , the other half was left abandoned following the tourism
halt after the September 11 attacks on the United States . Disney started to prepare the land for the resort in January 2010 , and construction began in the
summer of that year . At the time of this announcement on May 12 , 2010 , Disney did not say how much construction is expecting to cost , but it was mentioned
that approximately 800 jobs would be produced . When the `` Legendary Years '' buildings were first being made , a bridge named the Generation Gap Bridge was
constructed to connect both parts of Pop Century and made them accessible to each other . The bridge connects Pop Century to the Finding Nemo section of the Art
of Animation Resort . Theming ( edit ) The resort is designed `` with families in mind . ''
</item 14>

<item 15>
Disney's Art of Animation Resort
Four Seasons Hilton Holiday Inn Shades of Green Walt Disney World Dolphin Walt Disney World Swan Wyndham Coordinates : 28 ° 21 ′ 0.98 '' N 81 ° 32 ′ 54.59 '' W
﻿ / ﻿ 28.3502722 ° N 81.5484972 ° W ﻿ / 28.3502722 ; - 81.5484972 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Disney%27s_Art_of_Animation_Resort&oldid=799926127 '' Categories : Walt Disney World Hotels in Walt Disney World
Resort Hotel buildings completed in 2012 Hidden categories : Use mdy dates from September 2017 Coordinates on Wikidata Talk About Wikipedia Français Edit links
This page was last edited on 10 September 2017 , at 17 : 08 . About Wikipedia
</item 15>

<item 16>
Disney's Art of Animation Resort
Disney 's Art of Animation resort - wikipedia Disney 's Art of Animation resort Jump to : navigation , search Disney 's Art of Animation Resort Location ESPN
Wide World of Sports Resort Area Resort type Value resort Opened May 31 , 2012 Theme Walt Disney characters Areas Cars Finding Nemo The Lion King The Little
Mermaid Rooms 984 Suites 1,120 Green lodge yes Disney 's Art of Animation Resort is a resort within Walt Disney World Resort in Lake Buena Vista , Florida . It
is located where construction on the unfinished half of Disney 's Pop Century Resort was started but later abandoned after the September 11 attacks . The resort
is the first to be built in the complex in over seven years and the fifth to be placed in the value - priced category , along with Disney 's All - Star Sports
Resort , the All - Star Music Resort , the All - Star Movies Resort , and Disney 's Pop Century Resort . Family suites opened on May 31 , 2012 , and standard
rooms opened on September 15 , 2012 . Overview ( edit ) An incomplete Pop Century Legendary Years building can be seen across the Hourglass Lake .
</item 16>

<item 17>
Disney's Art of Animation Resort
The Landscape of Flavors Food Court serves omelets , pancakes , French toast , pizza , pasta , sandwiches , salads , burgers , burritos , ice cream and bakery
items . The food court seats 606 people . Pizza Delivery - pizza , sandwiches , salad , dessert and beverages are available in the evening for delivery to guest
rooms . Ink & Paint Shop - gift shop that offers a range of items from Disney souvenirs to Disney 's Art of Animation themed clothing . The store also has
grocery section that sells items including snacks , liquor , drinks , and sundries . Gallery ( edit ) Wikimedia Commons has media related to Disney 's Art of
Animation Resort . Sign at the entrance to the Art of Animation Resort Exterior of Animation Hall , central hall of the resort Swimming pool within the Finding
Nemo section of the resort References ( edit ) Jump up ^ `` Disney 's Art of Animation Resort '' . ^ Jump up to : `` New Disney hotel : Disney to build 2,000 -
room hotel dubbed Disney 's Art of Animation Resort '' . TheDailyDisney.com . Retrieved June 6 , 2010 .
</item 17>

<item 18>
The Nightmare Before Christmas
( 2014 ) Zootopia ( 2016 ) Moana ( 2016 ) Upcoming films Ralph Breaks the Internet : Wreck - It Ralph 2 ( 2018 ) Frozen 2 ( 2019 ) Associated productions The
Reluctant Dragon ( 1941 ) Victory Through Air Power ( 1943 ) Song of the South ( 1946 ) So Dear to My Heart ( 1949 ) Mary Poppins ( 1964 ) Bedknobs and
Broomsticks ( 1971 ) Pete 's Dragon ( 1977 ) Who Framed Roger Rabbit ( 1988 ) Enchanted ( 2007 ) People Executives Edwin Catmull Roy Conli Roy E.
</item 18>

<item 19>
Academy Award for Best Animated Feature
Book Portal Academy Award for Best Animated Feature Shrek -- Aron Warner ( 2001 ) Spirited Away -- Hayao Miyazaki ( 2002 ) Finding Nemo -- Andrew Stanton ( 2003
) The Incredibles -- Brad Bird ( 2004 ) Wallace & Gromit : The Curse of the Were - Rabbit -- Nick Park and Steve Box ( 2005 ) Happy Feet -- George Miller ( 2006
) Ratatouille -- Brad Bird ( 2007 ) WALL - E -- Andrew Stanton ( 2008 ) Up -- Pete Docter ( 2009 ) Toy Story 3 -- Lee Unkrich ( 2010 ) Rango -- Gore Verbinski (
2011 ) Brave -- Mark Andrews and Brenda Chapman ( 2012 ) Frozen -- Chris Buck , Jennifer Lee , and Peter Del Vecho ( 2013 ) Big Hero 6 -- Don Hall , Chris
Williams , and Roy Conli ( 2014 ) Inside Out -- Pete Docter and Jonas Rivera ( 2015 ) Zootopia -- Byron Howard , Rich Moore , and Clark Spencer ( 2016 )
Retrieved from `` https://en.wikipedia.org/w/index.
</item 19>

<item 20>
Disney's Art of Animation Resort
Floridian Resort & Spa Boulder Ridge Villas at Disney 's Wilderness Lodge Copper Creek Villas & Cabins at Disney 's Wilderness Lodge Epcot Resort Area Disney 's
Beach Club Resort Disney 's BoardWalk Inn Disney 's Yacht Club Resort Star Wars Hotel Disney 's Caribbean Beach Resort None Disney 's Beach Club Villas Disney
's BoardWalk Villas Disney Riviera Resort Animal Kingdom Resort Area Disney 's Animal Kingdom Lodge Disney 's Coronado Springs Resort Disney 's All - Star
Movies Resort Disney 's All - Star Music Resort Disney 's All - Star Sports Resort Disney 's Animal Kingdom Villas Disney Springs Resort Area None Disney 's
Port Orleans Resort - French Quarter Disney 's Port Orleans Resort - Riverside None Disney 's Old Key West Resort Disney 's Saratoga Springs Resort & Spa ESPN
Wide World of Sports Resort Area None None Disney 's Art of Animation Resort Disney 's Pop Century Resort None Campsites and cabins Disney 's Fort Wilderness
Resort & Campground Residental Golden Oak at Walt Disney World Resort Non-Disney Resorts B Resort & Spa Best Western Buena Vista Palace Doubletree Four Seasons
Hilton Holiday Inn Shades of Green Walt Disney World Dolphin Walt Disney World Swan Wyndham
</item 20>
=== END ITEM id=77fa75afa5788cce ===

=== ITEM id=986a66cab34fe5a8 ===
Gold sentences and facts:
Sentence 0: Dangal (English: "Wrestling competition" ) is a 2016 Indian Hindi-language biographical sports drama film loosely based on the story of Mahavir Singh Phogat, an amateur wrestler, who trains his daughters Geeta Phogat and Babita Kumari to be world-class wrestlers.
  Fact 0.0: Dangal's English title is "Wrestling competition".
  Fact 0.1: Dangal is a 2016 film.
  Fact 0.2: Dangal is an Indian film.
  Fact 0.3: Dangal is a Hindi-language film.
  Fact 0.4: Dangal is a biographical sports drama film.
  Fact 0.5: Dangal is loosely based on the story of Mahavir Singh Phogat.
  Fact 0.6: Mahavir Singh Phogat is an amateur wrestler.
  Fact 0.7: Mahavir Singh Phogat trains his daughters Geeta Phogat and Babita Kumari.
  Fact 0.8: Mahavir Singh Phogat trains his daughters to be world-class wrestlers.
Sentence 1: The Man from Snowy River II is a 1988 Australian drama film, the sequel to the 1982 film "The Man from Snowy River".
  Fact 1.0: The Man from Snowy River II is a 1988 film.
  Fact 1.1: The Man from Snowy River II is an Australian drama film.
  Fact 1.2: The Man from Snowy River II is the sequel to the 1982 film "The Man from Snowy River".

Retrieved items:
<item 1>
The Man from Snowy River (TV series)
The Man from Snowy River is an Australian adventure drama television series based on Banjo Paterson's poem "The Man from Snowy River".

 Released in Australia as "Banjo Paterson's The Man from Snowy River", the series was subsequently released in both the United States and the United Kingdom as
"Snowy River: The McGregor Saga".
</item 1>

<item 2>
The Apple Dumpling Gang (film)
The Apple Dumpling Gang is a 1975 American comedy-western film produced by Walt Disney Productions about a slick gambler named Russell Donovan (Bill Bixby) who
is duped into taking care of a group of orphans who eventually strike gold during the California Gold Rush.
</item 2>

<item 3>
Return to Snowy River
Return to Snowy River is the original motion picture soundtrack from the 1988 film "The Man from Snowy River II".

 The soundtrack album is named after the American title for the film.
</item 3>

<item 4>
Dangal (film)
Dangal (English: "Wrestling competition" ) is a 2016 Indian Hindi-language biographical sports drama film loosely based on the story of Mahavir Singh Phogat, an
amateur wrestler, who trains his daughters Geeta Phogat and Babita Kumari to be world-class wrestlers.

 It was directed by Nitesh Tiwari.

 Produced by Walt Disney Pictures, Aamir Khan Productions and UTV Motion Pictures, it stars Aamir Khan as the father.

 Both daughters go on to win medals at the 2010 Commonwealth Games.

 Babita won a silver medal at the Games, in the 51 kg class and gold at the 2014 Glasgow Games in the 55 kg class.

 In 2012, Geeta became the first Indian female wrestler to qualify for the Olympics.

 Mahavir's efforts inspired dozens of Indian women to take to wrestling.

 Fatima Sana Shaikh and Sanya Malhotra play the older selves of the sisters while Sakshi Tanwar plays their mother and Aparshakti Khurana, their cousin.
</item 4>

<item 5>
The Man from Snowy River II
The Man from Snowy River II is a 1988 Australian drama film, the sequel to the 1982 film "The Man from Snowy River".
</item 5>

<item 6>
The Man from Snowy River (1982 film)
The Man from Snowy River is a 1982 Australian drama film based on the Banjo Paterson poem "The Man from Snowy River".

 The film had a cast including Kirk Douglas in a dual role as the brothers Harrison (a character who appeared frequently in Paterson's poems) and Spur, Jack
Thompson as Clancy, Tom Burlinson as Jim Craig, Sigrid Thornton as Harrison's daughter Jessica, Terence Donovan as Jim's father Henry Craig, and Chris Haywood
as Curly.
</item 6>

<item 7>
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
</item 7>

<item 8>
No Man's Land (2013 film)
No Man's Land is a 2013 Chinese neo-western thriller film directed, co-written and co-produced by Ning Hao and starring Xu Zheng, Yu Nan, Huang Bo and Tobgye
(Tibetan actor also known as Duobuji).
</item 8>

<item 9>
The Man from Snowy River (soundtrack)
"The Man from Snowy River is the original motion picture soundtrack from the 1982 film "The Man from Snowy River".
</item 9>

<item 10>
The Man from Snowy River and Other Verses
The Man from Snowy River and Other Verses (1895) is the first collection of poems by Australian poet Banjo Paterson.

 It was released in hardback by Angus and Robertson in 1895, and features the poet's widely anthologised poems "The Man from Snowy River", "Clancy of the
Overflow", "Saltbush Bill" and "The Man from Ironbark".

 It also contains the poet's first two poems that featured in The Bulletin Debate, a famous dispute in "The Bulletin" magazine from 1892-93 between Paterson and
Henry Lawson.
</item 10>

<item 11>
The Blizzard (1923 film)
The Blizzard is a 1923 Swedish drama film directed by Mauritz Stiller, starring Einar Hanson, Mary Johnson, Pauline Brunius and Hugo Björne.

 The film's original Swedish title is Gunnar Hedes saga, which means "The story of Gunnar Hede".

 The narrative revolves a student who tries to save his family's mansion which is facing bankruptcy.

 The film is loosely based on the Selma Lagerlöf novel "The Tale of a Manor".
</item 11>

<item 12>
Around the World in 80 Days (1988 film)
Around the World in 80 Days is an Australian 48-minute direct-to-video animated film from Burbank Films Australia.

 It was originally released in 1988.

 The film is based on Jules Verne's classic French novel, "Around the World in 80 Days", first published in 1873, and was adapted by Leonard Lee.

 It was produced by Roz Phillips and featured original music by Simon Walker.

 The film imitated BRB Internacional's Spanish 1981 series, "La vuelta al mundo de Willy Fog", in its use of anthropomorphic animals in the human roles.

 The copyright in this film is now owned by Pulse Distribution and Entertainment and administered by digital rights management firm NuTech Digital.
</item 12>

<item 13>
Bitter Springs (film)
Bitter Springs is an Australian–British film directed by Ralph Smart and released in 1950.

 An Australian pioneer family leases a piece of land from the government in the Australian outback in 1900 and hires two inexperienced British men as drovers.

 Problems with local Aboriginal people arise over the possession of a waterhole.
</item 13>

<item 14>
Bougainville – Our Island Our Fight
Bougainville – Our Island Our Fight is a 1998 Australian documentary film.

 It was produced and directed by Wayne Coles-Janess.
</item 14>

<item 15>
Frozen (2013 film)
Frozen is a 2013 American 3D computer-animated musical fantasy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 53rd Disney animated feature film.

 Inspired by Hans Christian Andersen's fairy tale "The Snow Queen", the film tells the story of a fearless princess who sets off on a journey alongside a rugged
iceman, his loyal pet reindeer, and a naïve snowman to find her estranged sister, whose icy powers have inadvertently trapped the kingdom in eternal winter.
</item 15>

<item 16>
Bruce Rowland
Bruce Rowland (born May 9, 1942 in Melbourne) is a well-known Australian composer.

 He composed the soundtrack for the 1982 movie "The Man from Snowy River", as well as the soundtrack for its 1988 sequel "The Man from Snowy River II" (which
has the United States title of "Return to Snowy River", and the United Kingdom title of "The Untamed").

 Both films were based on Banjo Paterson's poem The Man from Snowy River.

 His other film scores include "Now and Forever" (1983), "Phar Lap" (1983), "Bushfire Moon" (1987), "Cheetah" (1989), "Weekend with Kate" (1990), "Gross
Misconduct" (1993), "Andre" (1994), "Lightning Jack" (1994), "Zeus and Roxanne" (1997) and the TV movie "" (1997).
</item 16>

<item 17>
The Man from Snowy River (poem)
"The Man from Snowy River" is a poem by Australian bush poet Banjo Paterson.

 It was first published in "The Bulletin", an Australian news magazine, on 26 April 1890, and was published by Angus & Robertson in October 1895, with other
poems by Paterson, in "The Man from Snowy River and Other Verses".
</item 17>

<item 18>
Mel Gibson filmography
Mel Gibson, AO, is an American actor, director, producer and screenwriter who made his acting debut on the Australian television drama series "The Sullivans"
(1976– 1983).

 While a student at the National Institute of Dramatic Art in Sydney, he was given an uncredited role in "I Never Promised You a Rose Garden" and subsequently
appeared as a leading actor in the micro budget surf drama "Summer City" (both in 1977).

 Gibson rose to prominence during the Australian New Wave cinema movement in the early 1980s, having appeared in his breakthrough role in George Miller's
dystopian action film "Mad Max" (1979), portraying the eponymous hero.

 He reprised the role in its sequels, "Mad Max 2" (1981) and "Mad Max Beyond Thunderdome" (1985).

 He appeared in Peter Weir's war drama "Gallipoli" (1981) and the romantic drama "The Year of Living Dangerously" (1982).
</item 18>

<item 19>
The Rescuers Down Under
The Rescuers Down Under is a 1990 American animated comedy-drama adventure film produced by Walt Disney Feature Animation and released by Walt Disney Pictures
on November 16, 1990.

 The 29th Disney animated feature film, the film is the sequel to the 1977 animated film "The Rescuers", which was based on the novels of Margery Sharp.

 Set in the Australian Outback, the film centers on Bernard and Bianca traveling to Australia to save a boy named Cody from a villainous poacher in pursuit of
an endangered bird of prey.
</item 19>

<item 20>
The Polar Bears
The Polar Bears is a 2012 3D computer animated short film presented by The Coca-Cola Company, produced by Ridley Scott, written by David Reynolds, and directed
by John Stevenson.

 The film features the voices of Lin-Manuel Miranda, Armie Hammer, Jonathan Adams, and Megyn Price.

 The film is based on Coca-Cola's iconic polar bears and was released on the company's website and YouTube channel on December 31, 2012.
</item 20>
=== END ITEM id=986a66cab34fe5a8 ===

=== ITEM id=bfa6bb243eabfa61 ===
Gold sentences and facts:
Sentence 0: Teide National Park (Spanish: "Parque nacional del Teide" , ] ) is a national park located in Tenerife (Canary Islands, Spain).
  Fact 0.0: The Spanish name of Teide National Park is 'Parque nacional del Teide'.
  Fact 0.1: Teide National Park is a national park.
  Fact 0.2: Teide National Park is located in Tenerife.
  Fact 0.3: Tenerife is in the Canary Islands, Spain.
Sentence 1: Garajonay National Park (Spanish: "Parque nacional de Garajonay" , ] ) is located in the center and north of the island of La Gomera, one of the Canary Islands (Spain).
  Fact 1.0: The Spanish name of Garajonay National Park is 'Parque nacional de Garajonay'.
  Fact 1.1: Garajonay National Park is located in the center of the island of La Gomera.
  Fact 1.2: Garajonay National Park is located in the north of the island of La Gomera.
  Fact 1.3: La Gomera is one of the Canary Islands in Spain.

Retrieved items:
<item 1>
Cay (volcano)
Cay is a stratovolcano in the South Volcanic Zone of the Andes in Aysén del General Carlos Ibáñez del Campo Region, Chile.

 The volcano is located 15 km northeast of the larger Maca Volcano and about 230 km of the Chile Trench at the intersection of NW-SE and NE-SW faults of the
Liquiñe-Ofqui Fault Zone.

 The volcano is composed from basalt and dacite and there is no evidence of Holocene activity.

 Below 1000m, several parasitic cones lie on the southwest flank of the volcano.
</item 1>

<item 2>
Guadarrama National Park
Sierra de Guadarrama National Park (in Spanish: "Parque Nacional de la Sierra de Guadarrama") is a national park in Spain, covering nearly 34,000 hectares, the
fifth largest in Spain's national parks system.

 The Guadarrama mountain range ("Sistema Central") contains some ecologically valuable areas, located in the Community of Madrid and Castile and León (provinces
of Segovia and Ávila).

 The law that regulates the recently approved national park was published in the BOE in  26, 2013 (2013--) .
</item 2>

<item 3>
Teide National Park
Teide National Park (Spanish: "Parque nacional del Teide" , ] ) is a national park located in Tenerife (Canary Islands, Spain).
</item 3>

<item 4>
Enagás
Enagás, S.A. (] , originally an initialism for Empresa Nacional del Gas) is a Spanish energy company and European TSO, which owns and operates the nation's gas
grid.

 The firm also owns four liquefied natural gas regasification terminals in the country, at Huelva, Barcelona, Cartagena and Gijon.

 In addition, it owns 50% of the plant BBG (Bilbao) and 100% of Gascan.

 The chairman of Enagás is Antonio Llardén Carratalá and his Chief Executive Officer is Marcelino Oreja Arburúa.

 The firm's headquarters are located in Madrid.

 Apart from Spain, Enagás has presence in Mexico, Perú, Chile, Sweden and in the Trans Adriatic Pipeline (TAP) European project.
</item 4>

<item 5>
Church of the Guanche People
The Church of the Guanche People (Spanish: "Iglesia del Pueblo Guanche" ) is a religious organisation, founded in 2001 in the city of San Cristóbal de La Laguna
(Tenerife, Canary Islands, Spain).

 It aims to perpetuate and spread the pagan religion of the ancient Guanche people.
</item 5>

<item 6>
Komodo National Park
Komodo National Park is a national park in Indonesia located within the Lesser Sunda Islands in the border region between the provinces of East Nusa Tenggara
and West Nusa Tenggara.

 The park includes the three larger islands Komodo, Padar and Rinca, and 26 smaller ones, with a total area of 1,733 km (603 km of it land).

 The national park was founded in 1980 to protect the Komodo dragon, the world's largest lizard.

 Later it was dedicated to protecting other species, including marine species.

 In 1991 the national park was declared a UNESCO World Heritage Site.
</item 6>

<item 7>
Landes de Gascogne Regional Natural Park
Landes de Gascogne Regional Natural Park (French: "Parc naturel régional des Landes de Gascogne") is a protected area of pine forest, wetland and oceanic
coastline located in the Aquitaine region of southwestern France.
</item 7>

<item 8>
Moel y Gydros
Moel y Gydros (English: Bare Hill of Gydros ) is a hill located just outside the Snowdonia National Park on the Gwynedd / Conwy border in North Wales.

 The B4501, Frongoch to Cerrigydrudion road skirts the hills lower slopes.
</item 8>

<item 9>
Alpine National Park
The Alpine National Park is a national park located in the Central Highlands and Alpine regions of Victoria, Australia.

 The 646000 ha national park is located northeast of Melbourne.

 It is the largest National Park in Victoria, and covers much of the higher areas of the Great Dividing Range in Victoria, including Victoria's highest point,
Mount Bogong at 1986 m and the associated subalpine woodland and grassland of the Bogong High Plains.

 The park's north-eastern boundary is along the border with New South Wales, where it abuts the Kosciuszko National Park.

 On 7 November 2008 the Alpine National Park was added to the Australian National Heritage List as one of eleven areas constituting the Australian Alps National
Parks and Reserves.
</item 9>

<item 10>
Training centre for release of the Atma-energy
Training centre for release of the Atma-energy (German: "Trainingszentrum zur Freisetzung der Atmaenergie"), also known as "Atman Foundation", was a new
religious movement active mainly on the island of Tenerife and in Germany.

 This sect was originally a splinter group of the Brahma Kumaris and is known for a police and media scare in which an alleged attempt to commit ritual suicide
took place in Teide National Park in Tenerife.

 The group believed in the end of the world but according to the religious studies scholar Georg Schmid and the sociologist Massimo Introvigne had no intention
of collective suicide.
</item 10>

<item 11>
Garajonay National Park
Garajonay National Park (Spanish: "Parque nacional de Garajonay" , ] ) is located in the center and north of the island of La Gomera, one of the Canary Islands
(Spain).

 It was declared a national park in 1981 and a World Heritage Site by UNESCO in 1986.

 It occupies 40 km (15 sq mi) and it extends into each of the six municipalities on the island.
</item 11>

<item 12>
Great Smoky Mountains National Park
Great Smoky Mountains National Park is a United States National Park and UNESCO World Heritage Site that straddles the ridgeline of the Great Smoky Mountains,
part of the Blue Ridge Mountains, which are a division of the larger Appalachian Mountain chain.

 The border between Tennessee and North Carolina runs northeast to southwest through the centerline of the park.

 It is the most visited national park in the United States with over 11.3 million recreational visitors in 2016.

 On its route from Maine to Georgia, the Appalachian Trail also passes through the center of the park.

 The park was chartered by the United States Congress in 1934 and officially dedicated by President Franklin Delano Roosevelt in 1940.
</item 12>

<item 13>
Adenocarpus viscosus
Adenocarpus viscosus is a shrubby species of flowering plant in the legume family Fabaceae, subfamily Faboideae.

 It is endemic to the Canary Islands where it is known locally as Codeso del Pico.

 It can be found above 1800 m on two of the islands, La Palma in Caldera de Tabouriente and Tenerife where it is a dominant shrub in Teide National Park and
occurs in parts of Corona Forestal Nature Park and Reserva Especial de las Palomas.
</item 13>

<item 14>
Gates of the Arctic National Park and Preserve
Gates of the Arctic National Park and Preserve is a U.S. National Park in Alaska.

 It is the northernmost national park in the U.S. (the entirety of the park lies north of the Arctic Circle) and the second largest at 8,472,506 acres ,
slightly larger in area than Belgium.

 The park consists primarily of portions of the Brooks Range of mountains.

 It was first protected as a U.S. National Monument on December 1, 1978, before becoming a national park and preserve two years later in 1980 upon passage of
the Alaska National Interest Lands Conservation Act.

 A large part of the park is protected in the Gates of the Arctic Wilderness which covers 7,167,192 acre .

 The wilderness area adjoins the Noatak Wilderness Area and together they form the largest contiguous wilderness in the United States.
</item 14>

<item 15>
Golf La Moraleja
Golf La Moraleja is one of Spain’s most important clubs.

 It is the largest Spanish golf club for its number of its holes and the largest in Europe located in a metropolitan area.

 Founded in 1973, it currently has four 18-hole golf courses, all rated par 72, designed by Jack Nicklaus.

 It also contains a 9-hole short course, 8 tennis courts, 12 paddle tennis courts, 2 squash courts, one covered and three open-air swimming pools, a gym and a
spa.

 Added to these are two clubhouses, a children’s chalet and a tennis clubhouse (on 1 and 2 courses), plus a prebuilt modular clubhouse for courses 3 and 4.

 Courses 1 and 2 are located at La Moraleja residential estate (Alcobendas, Madrid).

 Courses 3 and 4 are located in the municipality of Algete.

 It has 6,000 shareholder members.
</item 15>

<item 16>
Roque Cinchado
The Roque Cinchado is a rock formation, regarded as emblematic of the island of Tenerife (Canary Islands, Spain).

 It lies within the Teide National Park (a World Heritage Site) in the municipality of La Orotava, near the volcano of the same name, in the heart of the
island.

 The Roque Cinchado is one of the largest in the world by altitude, for the entire park totals more than 2000 metres.
</item 16>

<item 17>
Hermigua
Hermigua is a town and a municipality in the northeastern part of La Gomera in the province of Santa Cruz de Tenerife of the Canary Islands, Spain.

 It is located 12 km northwest of the island's capital, San Sebastián de la Gomera.

 The Garajonay National Park covers the southern part of the municipality.
</item 17>

<item 18>
Badiar National Park
Badiar National Park (French: "Parc National du Badiar" ) is a national park in Guinea, on the border with Senegal and contiguous with Senegal's much larger
Niokolo-Koba National Park.

 It was established on 30 May 1985 (by ordonnance N°124/PRG/85), partly in response to Senegal's concern about poaching in Niokolo-Koba National Park.

 Badiar is an International Union for Conservation of Nature Category II park.
</item 18>

<item 19>
North Cascades National Park
North Cascades National Park is a U.S. National Park located in the state of Washington.

 The park is the largest of the three National Park Service units that comprise the North Cascades National Park Service Complex.

 Several national wilderness areas and British Columbia parkland adjoin the National Park.

 The park features rugged mountain peaks and protects portions of the North Cascades range.
</item 19>

<item 20>
Tenerife
Tenerife ( ; ] ) is the largest and most populated island of the seven Canary Islands.

 It is also the most populated island of Spain, with a land area of 2034.38 km2 and 898,680 inhabitants, 43 percent of the total population of the Canary
Islands.

 Tenerife is the largest and most populous island of Macaronesia.
</item 20>
=== END ITEM id=bfa6bb243eabfa61 ===

=== ITEM id=e3f040330f0b1e6f ===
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
Bothriochloa ischaemum
Bothriochloa ischaemum is a species of perennial grass in the family Poaceae, found throughout much of the world.

 It is commonly known as yellow bluestem.

 Two varieties are recognized, of which "Bothriochloa ischaemum" var.

 "ischaemum" is native to Europe, Asia, and Africa and naturalized elsewhere, and var.

 "songarica" is native to Asia and naturalized elsewhere.

 Var.

 "songarica" is an invasive weed in Texas, where it is known as "King Ranch bluestem"; it has displaced native grasses in large areas of central and south
Texas.
</item 1>

<item 2>
Perilla frutescens
Perilla frutescens, commonly called perilla or Korean perilla, is a species of "Perilla" in the mint family Lamiaceae.

 It is an annual plant native to Southeast Asia and Indian highlands, and grown in the Korean peninsula, Southern China and India.

 Known as "deulkkae" (들깨 ) in Korean, the plant was introduced into Korea before the Unified Silla era, when it started to be widely cultivated.
</item 2>

<item 3>
Butea
Butea is a genus of flowering plants belonging to the pea family, Fabaceae.

 It is sometimes considered to have only two species, "B. monosperma" and "B. superba", or is expanded to include four or five species.
</item 3>

<item 4>
Samuel Bonsall Parish
"brachyloba", "Orobanche parishii" ssp.

 "parishii", "Perideridia parishii", "Phacelia parishii", "Plagiobothrys parishii", "Puccinellia parishii", "Silene parishii", "Solanum parishii", "Stipa
parishii", "Symphoricarpos parishii", "Tauschia parishii", "Trichostema parishii", "Viguiera parishii", and others.
</item 4>

<item 5>
Monardella lanceolata
Monardella lanceolata is a species of flowering plant in the mint family known by the common names mustang mint and mustang monardella.

 It is native to the mountains of California and Baja California, where it grows in chaparral, woodland, rocky slopes, and often disturbed habitat types.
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
Myrsine
Myrsine is a genus of flowering plants in the family Primulaceae.

 It was formerly placed in the family Myrsinaceae before this was merged into the Primulaceae.

 It is found nearly worldwide, primarily in tropical and subtropical areas.

 It contains about 200 species, including several notable radiations, such as the matipo of New Zealand and the kōlea of Hawaiʻ i (the New Zealand "black
matipo", "Pittosporum tenuifolium", is not related to "Myrsine").

 In the United States, members of this genus are known as colicwood.

 Some species, especially "M. africana", are grown as ornamental shrubs.
</item 7>

<item 8>
Agastache urticifolia
Agastache urticifolia is a species of flowering plant in the mint family known by the common name nettleleaf giant hyssop or horse mint.

 It is native to western North America from British Columbia to California to Colorado, where it grows in many habitat types.

 This is an aromatic perennial herb growing an erect stem with widely spaced leaves, each lance-shaped to nearly triangular and toothed.

 The leaves are up to 8 centimeters long and 7 wide.

 The inflorescence is a dense spike of many flowers.

 Each flower has long sepals tipped with bright purple and tubular corollas in shades of pink and purple.

 The fruit is a light brown, fuzzy nutlet about 2 millimeters long.

 The plant was used medicinally by several Native American groups, especially the leaves.
</item 8>

<item 9>
Stachys pycnantha
Stachys pycnantha is a species of flowering plant in the mint family known by the common name shortspike hedgenettle.

 It is native to California, where it is known from many types of mountain and foothill habitat.

 This mint produces several stems usually exceeding 60 centimeters in height.

 It is hairy and glandular and very aromatic.

 The leaves have lance-shaped or oval blades borne on short petioles.

 The inflorescence is usually a single cluster or interrupted series of a few clusters of flowers, with up to 12 flowers per cluster.

 The tubular corolla is up to a centimeter long and white to pink in color.

 It is borne in a hairy calyx of sepals.
</item 9>

<item 10>
Broughtonia
Broughtonia is a genus of orchids (family Orchidaceae) native to the Bahamas and the Greater Antilles.

 The genus is abbreviated Bro in trade journals.
</item 10>

<item 11>
Perilla ketone
Perilla ketone is a natural terpenoid that consists of a furan ring with a six-carbon side chain containing a ketone functional group.

 It is a colorless oil that is sensitive to oxygen, becoming colored upon standing.

 The ketone was identified in 1943 by Sebe as the main component of the essential oil of Perilla frutescens.

 Perilla ketone is present in the leaves and seeds of purple mint ("Perilla frutescens"), which is toxic to some animals.

 When cattle and horses consume purple mint when grazing in fields in which it grows, the perilla ketone causes pulmonary edema leading to a condition sometimes
called perilla mint toxicosis.
</item 11>

<item 12>
Shiso
Perilla frutescens var.

 "crispa", also called shiso ( , from Japanese シソ ) is a variety of species "Perilla frutescens" of the genus "Perilla", belonging to the mint family,
Lamiaceae.

 The plant occurs in red (purple-leaved) or green-leaved forms.

 Shiso is a perennial plant that may be cultivated as an annual in temperate climates, and occurs in both red- (or purple-) leaved and green forms.

 There are also frilly, ruffled-leaved forms called "chirimen-jiso" and forms that are red only on top, called "katamen-jiso".
</item 12>

<item 13>
Thonningia
Thonningia is a monotypic genus of flowering plants in the family Balanophoraceae containing the single species Thonningia sanguinea.

 It is distributed throughout much of southern and western Africa, particularly the tropical regions.

 Common names for the plant include ground pineapple.

 A familiar plant to humans, it has an extremely long list of common names in many African languages.

 Many names are inspired by the resemblance of the plant's inflorescence to a pineapple or palm tree.

 Some of the names can be translated as pineapple of the bush (from Anyi), duiker's kolanut (from Igala), and crown of the ground (from Yoruba).
</item 13>

<item 14>
Broussaisia
Broussaisia arguta, the kanawao, is a species of perennial flowering plant in the "Hydrangea" family, Hydrangeaceae, that is endemic to Hawaiʻ i.

 It is the only species in the monotypic genus Broussaisia.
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
Graph query row:
entity: Perilla
entity_types: ['__KGBuilder__', '__Entity__', 'Thing']
relationship: PART_OF
connected_to: Lamiaceae
connected_types: ['__KGBuilder__', '__Entity__', 'Thing']
</item 16>

<item 17>
Miltoniopsis
Miltoniopsis, abbreviated Mltnps in horticultural trade, is a genus of orchids native to Costa Rica, Panama, Venezuela, Colombia, Ecuador, and Peru.

 This genus comprises 5 species.

 Miltoniopsis's common name is Pansy Orchid.
</item 17>

<item 18>
Duranta
Duranta is a genus of flowering plants in the verbena family, Verbenaceae.

 It contains 17 species of shrubs and small trees that are native from southern Florida to Mexico and South America.

 They are commonly cultivated as hedges and ornamental plants.
</item 18>

<item 19>
Bognera
Bognera is a monotypic genus of flowering plants in the Araceae family.

 The single species that makes up the genus is Bognera recondita.

 The word "recondita" means "hidden" referring to the fact that the plant is only found in remote areas of Amazonian Brazil near the Peruvian border.

 The species was discovered in the late 1970s and was originally placed in the genus "Ulearum".

 In 1984 a new genus, "Bognera" named after the German Aroid specialist Josef Bogner, was created for it.

 "Bognera" is believed to be closely related to "Dieffenbachia".
</item 19>

<item 20>
Duranta erecta
Duranta erecta is a species of flowering shrub in the verbena family Verbenaceae, native from Mexico to South America and the Caribbean.

 It is widely cultivated as an ornamental plant in tropical and subtropical gardens throughout the world, and has become naturalized in many places.

 It is considered an invasive species in Australia, China, South Africa and on several Pacific Islands.

 Common names include golden dewdrop, pigeon berry, and skyflower.

 In Mexico, the native Nahuatl name for the plant is xcambocoché.

 In Tonga it is known as mavaetangi (tears of departure).
</item 20>
=== END ITEM id=e3f040330f0b1e6f ===
