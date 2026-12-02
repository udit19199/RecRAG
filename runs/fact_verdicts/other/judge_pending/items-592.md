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

=== ITEM id=f8fa902e46e2175b ===
Gold sentences and facts:
Sentence 0:  Most figures are all shaped with the body of Mickey Mouse but have different themed markings, colors, and patterns.
  Fact 0.0: Most figures are shaped with the body of Mickey Mouse.
  Fact 0.1: Most figures have different themed markings.
  Fact 0.2: Most figures have different themed colors.
  Fact 0.3: Most figures have different themed patterns.
Sentence 1:  He was created by Walt Disney and Ub Iwerks at the Walt Disney Studios in 1928.
  Fact 1.0: Mickey Mouse was created by Walt Disney.
  Fact 1.1: Mickey Mouse was created by Ub Iwerks.
  Fact 1.2: Mickey Mouse was created at the Walt Disney Studios.
  Fact 1.3: Mickey Mouse was created in 1928.

Retrieved items:
<item 1>
Jerry Beck
Peabody and Sherman", DreamWorks' "Madagascar", and "Bee Movie".

 Beck is also an entertainment industry consultant for TV and home entertainment productions and releases related to classic cartoons and operates the blog
"Cartoon Research."

 He appears frequently as a documentary subject and audio commentator on releases of A&E's "Cartoons Go to War" as well as DVD collections of "Looney Tunes",
"Popeye the Sailor", and "Woody Woodpecker" cartoons, on which he serves as consultant and curator.
</item 1>

<item 2>
John Lasseter
John Alan Lasseter (born January 12, 1957) is an American animator, film director, screenwriter, and film producer.

 He currently is the chief creative officer of Pixar Animation Studios, Walt Disney Animation Studios, and DisneyToon Studios.

 He is also the Principal Creative Advisor for Walt Disney Imagineering.
</item 2>

<item 3>
Man and the Moon
"Man and the Moon" is an episode of "Disneyland" which originally aired on December 28, 1955.

 It was directed by Disney animator Ward Kimball.

 It begins with a humorous look with a man's fascination with the Moon through animation.

 This segment features characteristics of the Moon depicted from William Shakespeare and children's nursery rhymes to lunar superstitions and scientific
research.

 Then Kimball comes on with some information on the Moon, supplemented by graphics.

 Kimball then introduces Dr. Wernher Von Braun, who discusses plans for a trip around the Moon.

 Dr. Wernher Von Braun was employed as a technical consultant on this film by Walt Disney, and on a number of other Disney films.

 He had a great knowledge of rockets, as he had helped to develop the V-2 rocket while working for Nazi Germany.
</item 3>

<item 4>
John Lasseter (born 1957) is an American animator, director, writer, and producer who led creative work at Pixar, Disney Animation, and DisneyToon, and advised
Walt Disney Imagineering. He directed Pixar’s pioneering shorts *Luxo Jr.* and *Red’s Dream*, and made his feature debut with 1995’s *Toy Story*. He
co-developed the *Toy Story* story and directed *Cars 2*; other listed films include *Toy Story
</item 4>

<item 5>
Jerry Beck
Jerry Beck (born February 9, 1955 in New York City) is an American animation historian, author, blogger, and video producer.

 The author and/or editor of several books on classic American animation and classic characters, including "The 50 Greatest Cartoons" (1994), "The Animated
Movie Guide" (2005), "Not Just Cartoons: Nicktoons!"

 (2007), "The Flintstones: The Official Guide to the Cartoon Classic" (2011), "The Hanna-Barbera Treasury: Rare Art Mementos from Your Favorite Cartoon
Classics" (2007), "The SpongeBob SquarePants Experience: A Deep Dive into the World of Bikini Bottom" (2013), "Pink Panther: The Ultimate Guide" (2005), and
"Looney Tunes and Merrie Melodies: A Complete Illustrated Guide to the Warner Bros.

 Cartoons" (with Will Friedwald, 1989) alongside "The 100 Greatest Looney Tunes Cartoons" (2010).

 He is also an authority on the making of modern films, with his books detailing the art of "Mr.
</item 5>

<item 6>
A wide-ranging collection of entries covers film, television, animation, games, music, performers, and fictional characters. Highlights include Batman
adaptations and soundtracks; Superman and Lex Luthor; *Adventure Time*, *SpongeBob SquarePants*, Disney animation, and Pixar; John Lasseter and Ralph Bakshi;
and adaptations of *A Christmas Carol*. It also profiles Lin-Manuel Miranda, Danny Elfman, Buddy Baker, actors, comedians, voice performers, and puppeteers,
</item 6>

<item 7>
Pete (Disney)
Pete (also called Peg-Leg Pete, Pistol Pete and Black Pete, among other names) is an anthropomorphic cartoon character created in 1925 by Walt Disney and Ub
Iwerks.

 He is a character of The Walt Disney Company and often appears as a nemesis and the main antagonist in Mickey Mouse universe stories.

 He was originally an anthropomorphic bear but with the advent of Mickey Mouse in 1928, he was defined as a cat.

 Pete is the oldest continuing Disney character, having debuted three years before Mickey Mouse in the cartoon "Alice Solves the Puzzle" (1925).
</item 7>

<item 8>
Townsend Coleman
Townsend Putnam Coleman III (born May 28, 1954) is an American voice actor who performed in many animated series and TV commercials beginning in the early
1980s.

 Among his most notable roles are Michaelangelo from "Teenage Mutant Ninja Turtles", Wayne Gretzky on "ProStars" and the title character in "Where's Waldo?

" and the eponymous "The Tick" and he also did additional voices in "Dexter's Laboratory", "The Powerpuff Girls", "Adventure Time", "Animaniacs", "The Buzz on
Maggie", "Camp Lazlo", "CatDog", "Catscratch", "Danny Phantom", "Dave the Barbarian", "", "The Fairly OddParents", "Foster's Home for Imaginary Friends",
"Gravity Falls", "Hi Hi Puffy AmiYumi", "", "The Loud House", "The Mighty B!

", "My Life As A Teenage Robot" and "The Replacements" and he also did the voice of Knotty in "" (1992) and he also did additional voices in films "Fantasia
2000" (1999) and "Sing" (2016)
</item 8>

<item 9>
Disney's Adventures of the Gummi Bears
The show is well-remembered for its theme music, written by Michael and Patty Silversher and creation of "gummiberry juice" which was a type of magic potion,
granting abilities, which allowed them to bounce away from their hunters.

 The theme song was performed by Joseph Williams, son of composer John Williams and one-time lead singer of Toto.
</item 9>

<item 10>
Mickey Mouse
Mickey Mouse is a funny animal cartoon character and the official mascot of The Walt Disney Company.

 He was created by Walt Disney and Ub Iwerks at the Walt Disney Studios in 1928.

 An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey has become one of the world's most recognizable
characters.
</item 10>

<item 11>
Donald Duck
Donald Duck is a cartoon character created in 1934 at Walt Disney Productions.

 Donald is an anthropomorphic white duck with a yellow-orange bill, legs, and feet.

 He typically wears a sailor shirt and cap with a bow tie.

 Donald is most famous for his semi-intelligible speech and his mischievous and temperamental personality.

 Along with his friend Mickey Mouse, Donald is one of the most popular Disney characters and was included in TV Guide's list of the 50 greatest cartoon
characters of all time in 2002.

 He has appeared in more films than any other Disney character, and is the most published comic book character in the world outside of the superhero genre.
</item 11>

<item 12>
Mickey's Christmas Carol
Mickey's Christmas Carol is a 1983 American animated featurette produced by Walt Disney Productions and released by Buena Vista Distribution.

 It was directed and produced by Burny Mattinson.

 The cartoon is an adaptation of Charles Dickens' "A Christmas Carol", starring Scrooge McDuck as Ebenezer Scrooge.

 Many other Disney characters, primarily from the Mickey Mouse universe, "Robin Hood", and "The Adventures of Ichabod and Mr. Toad", were cast throughout the
film.
</item 12>

<item 13>
Vinylmation
Vinylmation is a brand of 1.5", 3", and 9" vinyl collectibles sold at Disney theme parks, select Disney Stores, and the online Disney Store.

 The name "Vinylmation" is a combination of the word "Animation" and "Vinyl".

 Most figures are all shaped with the body of Mickey Mouse but have different themed markings, colors, and patterns.

 This means that all figures have round mouse ears, whether or not the painted character has them.

 This is accommodated by painting the ears with backgrounds - stars, stripes, rainbows - to match the painted character.

 The series exception is the Park Starz series which does not resemble Mickey at all, and more closely resembles iconic figures from the parks.

 Vinylmation was first introduced in July 2008, and the first figures were introduced in November 2008.
</item 13>

<item 14>
Manimal Vinyl
Manimal has offices in Los Angeles and New York City.

 In 2015, Manimal signed on with legendary avant-garde artist Yoko Ono to release the highly anticipated sequel to 2007's "Yes, I'm A Witch" with "Yes, I'm A
Witch Too" which features collaborations and remixes from Death Cab for Cutie, Miike Snow, Penguin Prison, Moby, Peter Bjorn and John, Cibo Matto, and Sparks.
</item 14>

<item 15>
Get a Horse!
Get a Horse!

 is a 2013 American 3D animated slapstick comedy short film, produced by Walt Disney Animation Studios.

 Combining black-and-white hand-drawn animation and color CGI animation, the short features the characters of the late 1920s "Mickey Mouse" cartoons, and
features archival recordings of Walt Disney in his posthumous role as Mickey Mouse.

 It is the first original Mickey Mouse theatrical animated short since "Runaway Brain" (1995), and the first appearance of Oswald the Lucky Rabbit in a Disney
animated production in 85 years.
</item 15>

<item 16>
Walt Disney Pictures, founded under that name in 1983, produces live-action films; Walt Disney Studios Motion Pictures distributes Disney studio releases,
succeeding Buena Vista (1953–2007). Disney highlights include *Bambi* (1942), *Pinocchio* (1940), and the 1989–99 Renaissance, spanning ten animated films from
*The Little Mermaid* to *Tarzan*. Buddy Baker scored several Disney films. Other entries cover Mickey and Donald, the
</item 16>

<item 17>
Manimal Vinyl
Manimal Vinyl is a Calabasas based record label founded in 2006 by experimental musician and fashion stylist, Paul Beahan.

 They were originally known as a psychedelic folk label that makes semi-annual tribute records for worldwide charities, having eventually switched to dance
music and progressive underground.

 They are the label who has release debut records from act ranging from Warpaint to Bat for Lashes and exclusive singles from Moby, Duran Duran, Carla Bruni,
Edward Sharpe and the Magnetic Zeros.

 In 2008, they founded the annual Manimal Festival in Pioneertown, California which ran from 2008-2010.

 The festival has featured line-ups with Edward Sharpe and the Magnetic Zeros, Warpaint, Ariel Pink and papercranes.

 Manimal has offices in Los Angeles and New York City.
</item 17>

<item 18>
Felix the Cat
Felix the Cat is a funny-animal cartoon character created in the silent film era.

 The anthropomorphic black cat with his black body, white eyes, and giant grin, coupled with the surrealism of the situations in which his cartoons place him,
combine to make Felix one of the most recognized cartoon characters in film history.

 Felix was the first character from animation to attain a level of popularity sufficient to draw movie audiences.
</item 18>

<item 19>
Pinocchio (1957 TV-musical)
Pinocchio, a 1957 television production of "Pinocchio", is a live (and live-action) musical version starring Mickey Rooney in the title role of the puppet who
wishes to become a real boy.

 Based on the novel by Carlo Collodi which also inspired the classic Walt Disney animated film, this version featured a now-forgotten new score by Alec Wilder
and William Engvick.

 It was telecast once on NBC as a television special, and, as far as is known, never rebroadcast by NBC, or even restaged with a different cast as was Rodgers
and Hammerstein's "Cinderella".

 Nor has it ever been issued on VHS or DVD.

 Other notable actors who appeared in the special included Walter Slezak (as Geppetto), Fran Allison (as the Blue Fairy), Martyn Green (as the Fox), Jerry
Colonna (as a Ringmaster), and Stubby Kaye as a Town Crier, a role he repeated in Wilder and Engvick's 1958 television musical, "Hansel and Gretel".

 "Pinocchio" was directed by noted Broadway choreographer Hanya Holm.
</item 19>

<item 20>
Bill Barretta
William Paul "Bill" Barretta (born June 19, 1964) is an American puppeteer and producer who has been performing with The Muppets since 1991, when he puppeteered
the body of Sinclair family patriarch, Earl Sinclair on "Dinosaurs".

 He later developed several new characters on "Muppets Tonight", including Pepe the King Prawn, Johnny Fiama, Big Mean Carl and Bobo the Bear.

 Along with having his own Muppet characters, Barretta has taken over several of Jim Henson's roles, such as Dr. Teeth, Rowlf the Dog, Mahna Mahna and Swedish
Chef, and briefly took over Jerry Nelson's role of Lew Zealand.

 His film debut as a principal puppeteer was in 1996's "Muppet Treasure Island" as Clueless Morgan.

 In addition, Barretta has produced two of the Muppets' television films, "It's a Very Merry Muppet Christmas Movie" (2002) and "The Muppets' Wizard of Oz"
(2005).

 Barretta also provides additional voices on "Kim Possible".
</item 20>
=== END ITEM id=f8fa902e46e2175b ===

=== ITEM id=66ad40e1e10bb942 ===
Gold sentences and facts:
Sentence 0: Philippe Petit ( French pronunciation : ​ ( filip pəti ) ; born 13 August 1949 ) is a French high - wire artist who gained fame for his high - wire walk between the Twin Towers of the World Trade Center in New York City , on the morning of August 7 , 1974 as well as his high wire walk between the Notre Dame cathedral in Paris , 1971 . For his unauthorized feat 400 metres ( 1,000 feet ) above the ground -- which he referred to as `` le coup '' -- he rigged a 200 - kilogram ( 440 - pound ) cable and used a custom - made 8 - metre ( 30 - foot ) long , 25 - kilogram ( 55 - pound ) balancing pole . He performed for 45 minutes , making eight passes along the wire . The following week , he celebrated his 25th birthday . All charges were dismissed in exchange for him doing a performance in Central Park for children .
  Fact 0.0: Philippe Petit is French.
  Fact 0.1: Philippe Petit was born on 13 August 1949.
  Fact 0.2: Philippe Petit is a high-wire artist.
  Fact 0.3: Philippe Petit gained fame for his high-wire walk between the Twin Towers of the World Trade Center in New York City.
  Fact 0.4: Philippe Petit's Twin Towers walk took place on the morning of 7 August 1974.
  Fact 0.5: Philippe Petit made a high-wire walk between the Notre Dame cathedral in Paris in 1971.
  Fact 0.6: Philippe Petit's feat was unauthorized.
  Fact 0.7: Philippe Petit's feat took place 400 metres (1,000 feet) above the ground.
  Fact 0.8: Philippe Petit referred to the feat as 'le coup'.
  Fact 0.9: Philippe Petit rigged a 200-kilogram (440-pound) cable.
  Fact 0.10: Philippe Petit used a custom-made balancing pole.
  Fact 0.11: The balancing pole was 8 metres (30 feet) long.
  Fact 0.12: The balancing pole weighed 25 kilograms (55 pounds).
  Fact 0.13: Philippe Petit performed for 45 minutes.
  Fact 0.14: Philippe Petit made eight passes along the wire.
  Fact 0.15: Philippe Petit celebrated his 25th birthday the following week.
  Fact 0.16: All charges against Philippe Petit were dismissed.
  Fact 0.17: The charges were dismissed in exchange for Philippe Petit doing a performance in Central Park for children.

Retrieved items:
<item 1>
Philippe Petit
The Port Authority of New York and New Jersey gave Petit a lifetime pass to the Twin Towers ' Observation Deck . He autographed a steel beam close to the point
where he began his walk . Petit 's high - wire walk is credited with bringing the Twin Towers much needed attention and even affection , as they initially had
been unpopular . Critics such as historian Lewis Mumford had regarded them as ugly and utilitarian in design , and too large a development for the area . The
Port Authority was having trouble renting out all of the office space . Mordicai Gerstein wrote and illustrated a children 's book , The Man Who Walked Between
The Towers ( 2003 ) , which won a Caldecott Medal for his art . It was adapted and produced as an animated short film by the same title , directed by Michael
Sporn and released in 2005 , which won several awards . The documentary film Man on Wire ( 2008 ) by UK director James Marsh is about Petit and his 1974 WTC
performance ; it won both the World Cinema Jury and Audience awards at the Sundance Film Festival 2008 .
</item 1>

<item 2>
Philippe Petit
Jump up ^ Higginbotham , Adam ( 19 January 2003 ) . `` The second part of Philippe Petit 's story '' . The Guardian . London . Jump up ^ Lichtenstein , Grace (
8 August 1974 ) . `` Stuntman , Eluding Guards , Walks a Tightrope Between Trade Center Towers '' . The New York Times . Retrieved 31 October 2010 . ^ Jump up
to : `` Before & After ; Talking of the Towers '' The New York Times . Jump up ^ Kilgannon , Corey ( 7 August 2005 ) . `` Tightrope Walk Between Twin Towers Is
Recalled '' . The New York Times . Jump up ^ kingkongphoto123 ( 2009 - 02 - 22 ) . `` My hero Phillipe Petit wins Oscar '' . YouTube . Retrieved 2012 - 06 - 27
. Jump up ^ Adam Higginbotham , `` Touching the Void '' , The Observer , 19 January 2003 Jump up ^ `` The House That Came Wired '' .
</item 2>

<item 3>
Philippe Petit
He performed for 45 minutes , making eight passes along the wire . The following week , he celebrated his 25th birthday . All charges were dismissed in exchange
for him doing a performance in Central Park for children . Since then , Petit has lived in New York , where he has been artist - in - residence at the Cathedral
of St. John the Divine , also a location of other aerial performances . He has done wire walking as part of official celebrations in New York , across the
United States , and in France and other countries , as well as teaching workshops on the art . In 2008 , Man on Wire , a documentary directed by James Marsh
about Petit 's walk between the towers , won numerous awards . He was also the subject of a children 's book and an animated adaptation of it , released in 2005
. The Walk , a movie based on Petit 's walk , was released in September 2015 , starring Joseph Gordon - Levitt as Petit and directed by Robert Zemeckis . He
also became adept at equestrianism , juggling , fencing , carpentry , rock - climbing , and bullfighting .
</item 3>

<item 4>
Philippe Petit
Among those who have associated with some of his projects are such artists as : Mikhail Baryshnikov , Werner Herzog , Annie Leibovitz , Miloš Forman , Volker
Schlöndorff , Twyla Tharp , Peter Beard , Marcel Marceau , Paul Auster , Paul Winter , Debra Winger , Robin Williams and Sting . Director James Signorelli
assisted with the creation of the book To Reach the Clouds ( 2002 ) , about the Twin Towers walk . In the book , Petit not only wrote about his spectacular feat
, and the events of his life which led up to it , but also expressed his feelings following the September 11 attacks during which the Twin Towers were destroyed
. He wrote that on that morning , `` My towers became our towers . I saw them collapse -- hurling , crushing thousands of lives . Disbelief preceded sorrow for
the obliteration of the buildings , perplexity descended before rage at the unbearable loss of life . ''
</item 4>

<item 5>
Philippe Petit
The song `` Stand Up Comedy '' by U2 on their twelfth album , No Line On The Horizon , references `` The wire is stretched in between our two towers '' . Petit
was the inspiration for the 5th Anniversary 9 / 11 cover of The New Yorker magazine ( Sep. 11 , 2006 ) , `` Soaring Spirit '' , by John Mavroudis ( concept )
and Owen Smith ( art ) . That cover was named Cover of the Year by the American Society of Magazine Editors ( ASME ) . The two - part cover was a first for The
New Yorker . See also ( edit ) Harry Gardiner Dan Goodwin Ivan Kristoff Owen Quinn Alain Robert The Flying Wallendas George Willig References ( edit ) Notes (
edit ) ^ Jump up to : Lichtenstein , Grace ( 8 August 1974 ) . `` Stuntman , Eluding Guards , Walks a Tightrope Between Trade Center Towers '' . The New York
Times . Retrieved 18 April 2008 .
</item 5>

<item 6>
Philippe Petit
MSA - The Man Who Walked Between The Towers . Co-produced by Michael Sporn Animation and Weston Woods Studios Philippe Petit Signature visible in the 1980s
photos of Philippe Petit crossing the Twin Towers along with others Philippe Petit : The journey across the high wire , TED2012 , Filmed Mar 2012 , Posted May
2012 . Retrieved from `` https://en.wikipedia.org/w/index.
</item 6>

<item 7>
Philippe Petit
Office workers , construction crews and policemen cheered him on . Planning ( edit ) Petit conceived his `` coup '' when he was 18 , when he first read about
the proposed construction of the Twin Towers and saw drawings of the project in a magazine , which he read while sitting at a dentist 's office in 1968 . Petit
was seized by the idea of performing there , and began collecting articles on the Towers whenever he could . What was called the `` artistic crime of the
century '' took Petit six years of planning , during which he learned everything he could about the buildings and their construction . In the same period , he
began to perform high wire walking at other famous places . Rigging his wire secretly , he performed as a combination of circus act and public display . In 1971
, he performed his first such walk between the towers of the cathedral of Notre Dame de Paris , while priests were simultaneously being ordained inside the
building . In 1973 , he walked a wire rigged between the two north pylons of the Sydney Harbour Bridge , in Sydney , Australia .
</item 7>

<item 8>
Philippe Petit
Screening the Past . Hager , Emily ( 12 August 2010 ) . `` Learning to Walk in the Slippers of a High - Wire Artist '' . New York Times . Retrieved 12 August
2010 . Green , Penelope ( 21 September 2006 ) . `` A High - Wire Master Touches Down '' . New York Times . Retrieved 18 April 2008 . Higginbotham , Adam ( 19
January 2003 ) . `` On top of the world '' . London : The Guardian . Lazarovic , Sarah ( 9 January 2002 ) . `` The Daredevil in the Clouds '' . The National
Post . Tomkins , Calvin ( 5 April 1999 ) . `` Onward and Upward with the Arts , `` The Man Who Walk on Air '' `` . The New Yorker . Mason , Anthony ( 3 February
2009 ) . `` The Great Feat Of Philippe Petit , CBS Evening News : Talking With The Man Who Walked The Twin Towers '' . CBS .
</item 8>

<item 9>
Philippe Petit
22 March 2013 -- via Wall Street Journal . Jump up ^ To Reach the Clouds : My High Wire Walk Between the Twin Towers - Philippe Petit - Google Books .
Books.google.com. 2002 - 09 - 04 . ISBN 9781429921862 . Retrieved 2012 - 06 - 27 . ^ Jump up to : To Reach the Clouds : My High Wire Walk Between the Twin
Towers - Philippe Petit - Google Books . Books.google.com . Retrieved 2012 - 06 - 27 . Jump up ^ ROBERT SHERMAN , `` FESTIVALS ENDING '' , New York Times , 7
August 1993 Jump up ^ `` Edward Suzuki Profile '' . Edward.net . Archived from the original on 6 June 2012 . Retrieved 27 June 2012 . Jump up ^ `` Press
Material - Philippe Petit '' ( PDF ) . cami.com . Retrieved 2012 - 06 - 27 . Jump up ^ `` 27 - Man On Wire ( Re-Wire ) '' . YouTube . 1974 - 08 - 07 .
</item 9>

<item 10>
Philippe Petit
The song , `` Sleepwalking , '' by Danish composer Ste van Holm is a tribute to Petit 's World Trade Center walk . The Low Anthem 's song , `` Boeing 737 '' ,
from their 2011 album Smart Flesh , refers to Petit 's Twin Towers walk . American rock band Incubus used a photo of Petit as the cover art for their album , If
Not Now , When ? ( 2011 ) . Colum McCann 's National Book Award - winning novel , Let the Great World Spin ( 2009 ) , features Petit 's Twin Towers walk as its
opening passage and a centrepiece to which numerous characters are connected . `` Funambulist '' , a song by American metal band Cormorant , is about his walk
between the Twin Towers . The song `` Step Out Of The Void '' by musician Howard Moss is a tribute to Philippe Petit , in the album Outside the Pale ( 2013 ) .
The song `` Man On A Wire '' by The Script on their fourth album , No Sound Without Silence , is influenced by Petit 's high - wire legacy .
</item 10>

<item 11>
Philippe Petit
led by the architect Santiago Calatrava ACT New York City , New York , United States medieval performance to celebrate the 25th anniversary of a New York City
youth program Crescendo Cathedral of Saint John the Divine New York City , New York , United States theatrical , allegorical New Year 's Eve performance on
three different wires set in the nave of the cathedral as the farewell tribute to The Very Reverend James Parks Morton , Dean of the Cathedral , and his wife
Pamela 1999 Millennium Countdown Walk Rose Center for Earth and Space at the American Museum of Natural History New York City , New York , United States
Inauguration of the center 2002 Arts on the High Wire January 11 , 2002 Hammerstein Ballroom New York City , New York , United States benefit performance for
the New York Arts Recovery Fund on an inclined wire , with clown Bill Irwin and pianist Évelyne Crochet Crystal Palace Jacob K. Javits Convention Center New
York City , New York , United States Crossing Broadway New York City , New York , United States inclined walk , fourteen stories high , for the television talk
show the Late Show with David Letterman ( performed regularly since 1993 ) Bibliography ( edit ) Philippe Petit ,
</item 11>

<item 12>
Philippe Petit
In planning for the Twin Towers walk , Petit had to learn how to accommodate such issues as the swaying of the high towers due to wind , which was part of their
design ; effects of wind and weather on the wire at that height , how to rig a 200 ft ( 61 m ) steel cable across the 138 ft ( 42 m ) gap between the towers (
at a height of 1,368 ft ( 417 m ) ) , and how to gain entry with his collaborators , first to scope out the conditions and lastly , to stage the project . They
had to get heavy equipment to the rooftops . He traveled to New York on numerous occasions to make first - hand observations . Since the towers were still under
construction , Petit and one of his collaborators , New York - based photographer Jim Moore , rented a helicopter to take aerial photographs of the buildings .
Jean - François and Jean - Louis helped him practice in a field in France , and accompanied him to take part in the final rigging of the project , as well as to
photograph it . Francis Brunn , a German juggler , provided financial support for the proposed project and its planning .
</item 12>

<item 13>
Philippe Petit
9 - 11 : Artists Respond feature entitled `` He Walks on Air 110 Stories High '' ( DC Comics , 2002 ) ISBN 978 - 1 - 56389 - 881 - 5 Ralph Keyes , Chancing It :
Why We Take Risks ( Little , Brown & Company , 1985 ) ISBN 0 - 316 - 49132 - 2 Angus K. Gillespie , Twin Towers : the Life of New York City 's World Trade
Center ( Rutgers University Press , 1999 ) ISBN 978 - 0 - 8135 - 2742 - 0 James Glanz and Eric Lipton , City in the Sky ( New York : Times Book , 2003 ) ISBN 0
- 8050 - 7691 - 3 Colum McCann , Let the Great World Spin ( New York : Random House , 2009 ) ISBN 978 - 0 - 8129 - 7399 - 0 Articles and interviews ( edit )
Rosenthal , Adam ( 1 September 2012 ) . `` Suspended Reading : Man on Wire , 9 / 11 and the Logic of the High - Wire . ''
</item 13>

<item 14>
Philippe Petit
Philippe Petit - wikipedia Philippe Petit Jump to : navigation , search Philippe Petit Petit at the 81st Academy Awards in February 2009 ( 1949 - 08 - 13 ) 13
August 1949 ( age 68 ) Nemours , Seine - et - Marne , France Occupation High - wire artist Philippe Petit ( French pronunciation : ​ ( filip pəti ) ; born 13
August 1949 ) is a French high - wire artist who gained fame for his high - wire walk between the Twin Towers of the World Trade Center in New York City , on
the morning of August 7 , 1974 as well as his high wire walk between the Notre Dame cathedral in Paris , 1971 . For his unauthorized feat 400 metres ( 1,000
feet ) above the ground -- which he referred to as `` le coup '' -- he rigged a 200 - kilogram ( 440 - pound ) cable and used a custom - made 8 - metre ( 30 -
foot ) long , 25 - kilogram ( 55 - pound ) balancing pole . He performed for 45 minutes , making eight passes along the wire .
</item 14>

<item 15>
Philippe Petit
I learned the backward somersault , the front somersault , the unicycle , the bicycle , the chair on the wire , jumping through hoops . But I thought , `` What
is the big deal here ? It looks almost ugly . '' So I started to discard those tricks and to reinvent my art . In June 1971 , Petit secretly installed a cable
between the two towers of Notre Dame de Paris . On the morning of June 26 , 1971 , he `` juggled balls '' and `` pranced back and forth '' as the crowd below
applauded . World Trade Center walk ( edit ) Before his Twin Towers walk , Petit was known to New Yorkers for his frequent tightrope - walking performances and
magic shows in the parks of New York , especially Washington Square Park . Petit 's most famous performance was in August 1974 , conducted on a wire between the
roofs of the Twin Towers of the World Trade Center in Manhattan , a quarter mile above the ground . He performed for 45 minutes , making eight passes along the
wire , during which he walked , danced , lay down on the wire , and saluted watchers from a kneeling position .
</item 15>

<item 16>
Philippe Petit
The New York Times . Retrieved 18 April 2008 . Combining the cunning of a second - story man with the nerve of an Evel Knievel , a French high - wire artist
sneaked past guards at the World Trade center , ran a cable between the tops of its twin towers and tightrope - walked across it yesterday morning . ^ Jump up
to : Marsh , James ( Director ) ( 2008 ) . Man on Wire ( Documentary ) . Jump up ^ Tomkins , Calvin , `` The Man Who Walks on Air , '' New Yorker Magazine ,
1999 , excerpted in Life Story , by David Remnick , Modern Library Paperback edition , 2001 . Jump up ^ `` Sneaky Juggler Has Ball Up In Sky At Notre Dame '' .
The Ogden - Standard Examiner ( AP story ) . June 27 , 1971 . p. 1 . Jump up ^ `` WGBH American Experience . New York : The Center of the World - PBS '' . Jump
up ^ Man On Wire DVD , `` Philippe Petit 's Sydney Harbor Bridge Crossing '' bonus feature .
</item 16>

<item 17>
Philippe Petit
Besides paying tribute to those who were killed , Petit also called for a rebuilding of the towers , promising that `` When the towers again twin - tickle the
clouds , I offer to walk again , to be the expression of the builders ' collective voice . Together , we will rejoice in an aerial song of victory . ''
Notwithstanding Petit 's wishes , the Twin Towers were eventually replaced by a different complex of buildings , thus precluding the possibility of Petit ( or
anyone else ) repeating a similar feat at the World Trade Center site . Legacy and honors ( edit ) James Park Morton Interfaith Award Streb Action Maverick
Award The Byrdcliffe Award Works and performances ( edit ) Major high - wire performances ( edit ) This section does not cite any sources . Please help improve
this section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( August 2017 ) ( Learn how and when to remove this
template message ) Year Walk Location Notes 1971 Vallauris Vallauris , Alpes - Maritimes , France performance for artist Pablo Picasso 's 90th birthday Notre
Dame Cathedral Notre Dame Cathedral Paris ,
</item 17>

<item 18>
Philippe Petit
Petit and his crew gained entry into the towers several times and hid in upper floors and on the roofs of the unfinished buildings in order to study security
measures , in addition to analyzing the construction and identifying places to anchor the wire and cavalletti . Using his own observations , drawings , and
Moore 's photographs , Petit constructed a scale model of the towers in order to design the needed rigging to prepare for the wire walk . Working from an ID of
an American who worked in the building , Petit made fake identification cards for himself and his collaborators ( claiming that they were contractors who were
installing an electrified fence on the roof ) to gain access to the buildings . Prior to this , Petit had carefully observed the clothes worn by construction
workers and the kinds of tools they carried . He also took note of the clothing of office workers so that some of his collaborators could pose as white collar
workers . He observed what time the workers arrived and left , so he could determine when he would have roof access . As the target date of his `` coup ''
approached , he claimed to be a journalist with Metropolis , a French architecture magazine , so that he could gain permission to interview the workers on the
roof .
</item 18>

<item 19>
Philippe Petit
National Geographic Explorer Special 1994 The Man on the Wire Germany Documentary of the rigging and artistic preparations for Historischer Hochseillauf ,
Hessischer Rundfunk Television 1994 Historischer Hochseillauf Germany Live broadcast of the walk , Hessischer Rundfunk Television , directed by Sacha Arnz 1995
Mondo France Costa Gavras Productions , directed by Tony Gatlif 1995 Secrets of Lost Empires : The Incas Peru PBS / NOVA and BBC co-production , directed by
Michael Barnes 2003 The Center of the World of New York City : A Documentary Film , Episode 8 : People & Events : Philippe Petit ( 1948 - ) New York City PBS
2005 The Man Who Walked Between the Towers USA Michael Sporn Animation and Weston Woods Studios 2008 Man on Wire UK Wall to Wall / Red Box Films , directed by
James Marsh , Academy Award winning documentary 2015 The Walk US 3D biographical drama directed by Robert Zemeckis and starring Joseph Gordon - Levitt as Petit
. In culture ( edit ) The song , `` Man on Wire '' by the band 27 is a tribute to Philippe Petit .
</item 19>

<item 20>
Philippe Petit
CBS . Colbert , Stephen ( 27 January 2009 ) . `` Philippe Petit '' . Comedy Central . Langston , Bonnie ( 24 April 2009 ) . `` Still Working the Wire '' . Daily
Freeman . Tucker , Reed ( 13 April 2008 ) . `` The Man Who Walked Between the Twin Towers Stars in a New Documentary on his High - Wire Act '' . New York Post .
Heller , Sabine ( 10 May 2010 ) . `` Philippe Petit , Man On Wire : `` I 'm Afraid of Animals With Too Many Legs or No Legs at All '' `` . Huffington Post .
Grace , Lichtenstein ( 8 August 1974 ) . `` Stuntman , Eluding Guards , Walks a Tightrope Between Trade Center Towers '' . New York Times . `` Not My Job :
Philippe Petit '' . NPR. 7 February 2009 . External links ( edit ) Columbia Artists Management Inc . -- Philippe Petit Wikimedia Commons has media related to
Philippe Petit . MSA - The Man Who Walked Between The Towers .
</item 20>
=== END ITEM id=66ad40e1e10bb942 ===

=== ITEM id=2c07ff1b3bc92dd7 ===
Gold sentences and facts:
Sentence 0: More Hot Rocks (Big Hits & Fazed Cookies) is the second compilation album of Rolling Stones music released by former manager Allen Klein's ABKCO Records (who usurped control of the band's Decca/London material in 1970) after the band's departure from Decca and Klein.
  Fact 0.0: More Hot Rocks (Big Hits & Fazed Cookies) is the second compilation album of Rolling Stones music.
  Fact 0.1: More Hot Rocks was released by ABKCO Records.
  Fact 0.2: ABKCO Records is run by former manager Allen Klein.
  Fact 0.3: Allen Klein usurped control of the Rolling Stones' Decca/London material in 1970.
  Fact 0.4: More Hot Rocks was released after the Rolling Stones departed from Decca.
  Fact 0.5: More Hot Rocks was released after the Rolling Stones departed from Allen Klein.
Sentence 1: Allen Klein (December 18, 1931 July 4, 2009) was an American businessman, music publisher, writers' representative, filmmaker and record label executive, most noted for his tough persona and aggressive, innovative negotiation tactics, many of which established higher industry standards for compensating recording artists.
  Fact 1.0: Allen Klein was born December 18, 1931.
  Fact 1.1: Allen Klein died July 4, 2009.
  Fact 1.2: Allen Klein was an American businessman.
  Fact 1.3: Allen Klein was a music publisher.
  Fact 1.4: Allen Klein was a writers' representative.
  Fact 1.5: Allen Klein was a filmmaker.
  Fact 1.6: Allen Klein was a record label executive.
  Fact 1.7: Allen Klein was most noted for his tough persona.
  Fact 1.8: Allen Klein was most noted for aggressive, innovative negotiation tactics.
  Fact 1.9: Many of Allen Klein's negotiation tactics established higher industry standards for compensating recording artists.
Sentence 2:  He first scored massive monetary and contractual windfalls for Buddy Knox and Jimmy Bowen, one-hit rockabillies of the late 1950s, then parlayed his early successes into a position managing Sam Cooke, and eventually managed the Beatles and the Rolling Stones simultaneously, along with many other artists, becoming one of the most powerful individuals in the music industry during his era.
  Fact 2.0: Allen Klein first scored massive monetary windfalls for Buddy Knox.
  Fact 2.1: Allen Klein first scored massive contractual windfalls for Buddy Knox.
  Fact 2.2: Allen Klein first scored massive monetary windfalls for Jimmy Bowen.
  Fact 2.3: Allen Klein first scored massive contractual windfalls for Jimmy Bowen.
  Fact 2.4: Buddy Knox and Jimmy Bowen were one-hit rockabillies of the late 1950s.
  Fact 2.5: Allen Klein later parlayed his early successes into a position managing Sam Cooke.
  Fact 2.6: Allen Klein eventually managed the Beatles.
  Fact 2.7: Allen Klein eventually managed the Rolling Stones.
  Fact 2.8: Allen Klein managed the Beatles and the Rolling Stones simultaneously.
  Fact 2.9: Allen Klein managed many other artists.
  Fact 2.10: Allen Klein became one of the most powerful individuals in the music industry during his era.

Retrieved items:
<item 1>
Blitz Kids
The Blitz Kids were a group of young people who frequented the weekly Blitz club-night in Covent Garden, London in 1979-80, and are credited with launching the
New Romantic subcultural movement.

 It was Andrew Czezowski (Ex manager of The Damned) and Susan Carrington who went on to start The Roxy club with Barry Jones that introduced Steve Strange and
Rusty Egan to the Blitz in Covent Garden, which started the New Romantic Movement.

 Among the many attendees were Rusty Egan, Steve Strange, Boy George, Marilyn, Alice Temple, Perri Lister, Princess Julia, Philip Sallon, Carl Teper and Martin
Degville (later to be the frontman of Tony James' Sigue Sigue Sputnik).

 Crucially, the club lay between two art colleges (St Martin's School and Central School) and became a testbed for student fashion designers who set London
ablaze during the 1980s.
</item 1>

<item 2>
Bigtop Records
Bigtop Records was an American record label started by music executive Johnny Bienstock and the major music publisher Hill & Range Music and was co-owned along
with Big Top Record Distributors (sic).

 Hit artists included Del Shannon, Johnny and the Hurricanes, Lou Johnson, Sammy Turner, Don and Juan, and Toni Fisher.

 Big Top Record Distributors also distributed Paul Case's Dunes Records label in the early 60's, which had hits from Ray Peterson ("Corrina, Corrina") and
Curtis Lee ("Pretty Little Angel Eyes"), both records produced by Phil Spector.

 Bell Records briefly distributed Bigtop prior to the label closing, around 1965.

 "Bigtop" also released two Mad Magazine music parody themed albums; "Mad Twists Rock 'N' Roll" and "Fink Along With Mad" in 1963.
</item 2>

<item 3>
Sargent House
Sargent House is an American management company and record label based in Los Angeles.

 It was founded in June 2006 by Cathy Pellow, who is a music video commissioner for Atlantic Records and also owns a music video production company called
Refused TV.

 Pellow began managing the rock outfit RX Bandits in 2006.

 The band needed to release its new album "...And the Battle Begun", so Pellow decided to launch her own record label (also to be able to do things differently
from the traditional model of record labels).

 From that point onward, Pellow continued to manage bands and release records, all under the Sargent House banner.
</item 3>

<item 4>
This Mortal Coil
This Mortal Coil was a music collective led by Ivo Watts-Russell, founder of the British record label 4AD.

 Although Watts-Russell and John Fryer were technically the only two official members, the band's recorded output featured a large rotating cast of supporting
artists, many of whom were otherwise associated with 4AD, including members of Cocteau Twins, Colourbox, and Dead Can Dance.

 The project became known for its gothic, dream pop sound, and released three full albums beginning in 1984 with "It'll End in Tears".
</item 4>

<item 5>
2120 South Michigan Ave.
2120 South Michigan Ave. is the fifteenth studio album by George Thorogood and the Destroyers.

 It was released on June 14, 2011 on the Capitol Records label.

 The album peaked at #2 on the "Billboard" Top Blues Albums chart.

 The title refers to the address of the offices and recording studios of Chess Records in Chicago.

 The album contains ten covers of songs recorded on Chess Records by artists such as Chuck Berry, Bo Diddley, Willie Dixon, and Muddy Waters; plus a cover of
The Rolling Stones' instrumental "2120 South Michigan Avenue" and two original songs about Chess Records artists.

 Capitol Records approached Thorogood with the idea for the album and selected most of the songs.

 Buddy Guy and Charlie Musselwhite perform on the album, although their work was added after primary recording was complete.
</item 5>

<item 6>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 6>

<item 7>
Winwood (album)
Winwood is the first compilation album of music featuring Steve Winwood.

 This two-record set was issued in 1971 by United Artists Records and features music which Winwood performed with The Spencer Davis Group, Powerhouse, Traffic
and Blind Faith.

 UA Records issued this album after Winwood's band Traffic left UA when their home label Island Records set up their own American operation.

 Issued without Winwood's authorization as catalogue number UAS-9950, it was taken off the market after legal action by Winwood and Island Records.

 It was then reissued with minor changes as catalogue number UAS-9964.

 Currently out of print, it was issued on CD by Universal Music of Japan for the Japanese market.
</item 7>

<item 8>
More Hot Rocks (Big Hits &amp; Fazed Cookies)
More Hot Rocks (Big Hits & Fazed Cookies) is the second compilation album of Rolling Stones music released by former manager Allen Klein's ABKCO Records (who
usurped control of the band's Decca/London material in 1970) after the band's departure from Decca and Klein.

 Released in late 1972 as the follow-up to the hugely successful "Hot Rocks 1964–1971", it was another success for Klein and ABKCO.
</item 8>

<item 9>
Lonesome Pine Fiddlers
None of them ever had a music lesson yet excelled on every instrument they touched.

 Natives of the Gilbert Creek region of southern West Virginia, Cousin Ezra, along with brothers Ireland (Lazy Ned) and Curly Ray Cline, were part of the
original Lonesome Pine Fiddlers from about 1938, a group that worked on radio at WHIS Bluefield, West Virginia.

 During World War II, Ned was killed in action.

 When the Pine Fiddlers resumed regular daily broadcasts, Charlie, who played multiple instruments, joined them on a regular basis.

 Charlie returned to the Fiddlers briefly before becoming a member of Bill Monroe's Blue Grass Boys.

 During 1952-1955, Charlie worked off and on with Monroe, recording some 38 songs, all on Decca.

 It has been said that he played every instrument at one time or another in the Monroe group except mandolin.

 Charlie spent most of 1953 back with the Lonesome Pine Fiddlers working at WJR radio in Detroit.

 When Ezra brought the band to Pikeville, Kentucky, in November, Charlie rejoined Bill Monroe.
</item 9>

<item 10>
The J. Geils Band
The J. Geils Band was an American rock band formed in 1968, in Worcester, Massachusetts, under the leadership of guitarist John "J." Geils.

 The other band members included vocalist Peter Wolf, harmonica player Richard "Magic Dick" Salwitz, drummer Stephen Bladd, vocalist/keyboardist Seth Justman
and bassist Danny Klein.

 Wolf and Justman served as principal songwriters.

 The band played R&B-influenced blues rock during the 1970s and soon achieved commercial success before moving towards a more mainstream radio-friendly sound in
the early 1980s, which brought the band to its commercial peak.

 After Wolf left the band in 1983 to pursue a solo career, the band released one more album in 1984 with Justman on lead vocals before breaking up in 1985.

 Beginning in 1999, the band had several reunions prior to the death of its namesake founder J. Geils on April 11, 2017.
</item 10>

<item 11>
Go Too
Go Too (1977) is Go's third album.

 Go was founded by Stomu Yamashta, Steve Winwood and Michael Shrieve.

 For this album, Jess Roden replaced Steve Winwood (who had left the group).

 The style of the music became modified accordingly.

 In addition, Linda Lewis was hired as a singer.

 Together with Paul Jackson, Jr. and the orchestra of Martyn Ford the album unified various soundscapes.
</item 11>

<item 12>
George Thorogood
George Thorogood (born February 24, 1950) is an American musician, singer and songwriter from Wilmington, Delaware.

 His "high-energy boogie-blues" sound became a staple of 1980s rock radio, with hits like his original songs "Bad to the Bone" and "I Drink Alone".

 He has also helped popularize older songs by American icons, such as "Move It on Over", "Who Do You Love?

", and "House Rent Boogie/One Bourbon, One Scotch, One Beer", which became staples of classic rock radio.
</item 12>

<item 13>
Hot Rocks 1964–1971
Hot Rocks 1964–1971 is the first compilation album of Rolling Stones music released by former manager Allen Klein's ABKCO Records (who gained control of the
band's Decca/London material in 1970) after the band's departure from Decca and Klein.

 Released in late 1971, it proved to be The Rolling Stones' biggest-selling release of their career and an enduring and popular retrospective.
</item 13>

<item 14>
Music West Records
Music West Records was an independent record company founded by Allan Kaplan on December 1985 in San Rafael, California.

 The company was initially formed to promote Ray Lynch.

 During its run, artists released under the record company included Jim Chappell, Kenneth Nash, Chris Spheeris, and Øystein Sevåg.

 According to Gary Chappell, the manufacturer for Music West, the artists originated independently, claiming that the company's idea "has a statement that comes
directly from the
</item 14>

<item 15>
Allen Klein
Allen Klein (December 18, 1931 July 4, 2009) was an American businessman, music publisher, writers' representative, filmmaker and record label executive, most
noted for his tough persona and aggressive, innovative negotiation tactics, many of which established higher industry standards for compensating recording
artists.

 He founded ABKCO Music & Records Incorporated.

 Klein revolutionized the income potential of recording artists, who previously had been routinely victimized by onerous record company contracts.

 He first scored massive monetary and contractual windfalls for Buddy Knox and Jimmy Bowen, one-hit rockabillies of the late 1950s, then parlayed his early
successes into a position managing Sam Cooke, and eventually managed the Beatles and the Rolling Stones simultaneously, along with many other artists, becoming
one of the most powerful individuals in the music industry during his era.
</item 15>

<item 16>
Rock Star (TV series)
Rock Star is a television series produced by Mark Burnett, David Goffin, and Lisa Hennessy in which aspiring singers from all around the world competed to
become the lead singer of a featured group.

 It debuted on CBS on July 11, 2005, to mediocre ratings.

 The show was hosted by television personality and commercial spokeswoman Brooke Burke and Jane's Addiction & Red Hot Chili Peppers lead guitarist Dave Navarro.

 In Australian band INXS chose J.D. Fortune as their new lead singer.

 For , the band Rock Star Supernova chose Lukas Rossi as the lead singer of their new supergroup.
</item 16>

<item 17>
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
</item 17>

<item 18>
Rock Star Supernova
Rock Star Supernova was a reality television-formed supergroup consisting of drummer Tommy Lee (Mötley Crüe), bassist Jason Newsted (ex-Metallica), guitarist
Gilby Clarke (ex-Guns N' Roses) and singer Lukas Rossi.

 The band was formed during the second season of the Rock Star Reality TV series which was called .
</item 18>

<item 19>
Let Rock Rule Tour
The Let Rock Rule Tour was a concert tour by American hard rock band Aerosmith that featured Slash (with Myles Kennedy and the Conspirators) as the opening act.

 The tour sent both acts to various locations across North America from July to September 2014 and included two festival concerts and eighteen regular concerts.

 In addition, Aerosmith performed a private show in the middle of the tour.

 Slash with Myles Kennedy & the Conspirators did not perform at Rock Fest in Wisconsin or at the private show, but performed at all of the other concerts.
</item 19>

<item 20>
Hot Streets
Hot Streets is the tenth studio album (twelfth overall) by the American band Chicago, released in 1978.

 In many ways, "Hot Streets" marked the beginning of a new era for the band, turning to disco music, a move which would be derided in retrospect.

 It was also the band's first album with all-new material released since their second that didn't have a numbered title.

 It was also the first album not to feature original guitarist/vocalist Terry Kath, who died from an accidental self-inflicted gunshot wound in January 1978.

 He was replaced by Donnie Dacus on this album.
</item 20>
=== END ITEM id=2c07ff1b3bc92dd7 ===
