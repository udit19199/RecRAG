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

=== ITEM id=ae83d94e1b5eaac2 ===
Gold sentences and facts:
Sentence 0: DJ Lance Rock -- ( Portrayed by Lance Robertson U.S. , voice dubbed by Ortis Deley in the UK ) A DJ who is the narrator and friend of the other characters and the series ' host . Muno -- ( Voiced by Adam Deibert U.S. , Bob Golding UK ) A friendly red cyclops boy . He 's the tallest , is somewhat clumsy and has a close bond with Foofa ( though she also bonds with Brobee in the same way ) . He is also the band 's guitarist . In the episodes `` Family '' , `` Circus '' , and `` Baby '' , his family makes an appearance . During Super Bowl XLIV , he appeared in a commercial for the Kia Sorento . His realm resembles the moon , another planet , or a desert and he has a pet horse . He has three stomachs as seen in the X-ray in the Season 1 episode `` Halloween '' ( # 13 ) . However another X-ray in the Season 1 episode `` Imagine '' ( # 20 ) shows him with one stomach , a normal heart and lungs . His catchphrase is `` Razzle Dazzle '' . Foofa -- ( Voiced by Emma Jacobs - Briggs U.S. , Teresa Gallagher UK ) A female flower bubble character who 's `` pink and happy . '' She likes flowers , rainbows and unicorns . Her instrument is the tambourine . Her realm is a spring or summer meadow . Brobee -- ( Voiced by Amos Watene U.S. , Simon Feilder UK ) A small , green monster boy and the baby of the gabbas . He is the drummer for the Gabba band . He is the one of the characters whose facial expression changes depending on the situation ; his normal face turning into a frown , and vice versa . He is often subjected to trying new foods . His realm is a vast autumn forest . It is mentioned that he is four years old . Toodee -- ( Voiced by Erin Pearce U.S. , Jonell Elliot UK ) A blue arctic female cat - dragon who loves to have fun . She has a close bond with Plex and is the bassist for the Gabba band . She resides in a winter arctic realm , with icicles . Plex -- ( Voiced by Christian Jacobs U.S. , Simon Feilder UK ) A magic yellow robot boy and the oldest of the gabbas and he is Toodee 's love instest . He is portrayed as being smart and as the leader of Gabba Land . Plex usually teaches lessons to his friends and is a father figure to the gang . He can also use his special ray to bring things into existence . His instrument is the keytar . He has no realm in particular , though he seems to have a `` docking station '' between Foofa and Brobee 's realms . In `` Gabbaland Begins '' , Plex is the last in DJ Lance 's original creations after he goes through Muno , Foofa , Brobee , and Toodee , although , Brobee is supposedly a four - year - old in the series . Gooble - ( Voiced by Joel Fox U.S. ) A ghost who is always so sad and crying . He resides in a haunted house located in a non-gabba land - place named `` Gooble Land '' .
  Fact 0.0: DJ Lance Rock is portrayed by Lance Robertson in the U.S.
  Fact 0.1: DJ Lance Rock's voice is dubbed by Ortis Deley in the UK.
  Fact 0.2: DJ Lance Rock is a DJ.
  Fact 0.3: DJ Lance Rock is the narrator of the series.
  Fact 0.4: DJ Lance Rock is a friend of the other characters.
  Fact 0.5: DJ Lance Rock is the host of the series.
  Fact 0.6: Muno is voiced by Adam Deibert in the U.S.
  Fact 0.7: Muno is voiced by Bob Golding in the UK.
  Fact 0.8: Muno is a friendly red cyclops boy.
  Fact 0.9: Muno is the tallest.
  Fact 0.10: Muno is somewhat clumsy.
  Fact 0.11: Muno has a close bond with Foofa.
  Fact 0.12: Foofa also bonds with Brobee in the same way.
  Fact 0.13: Muno is also the band's guitarist.
  Fact 0.14: Muno's family makes an appearance in the episodes 'Family', 'Circus', and 'Baby'.
  Fact 0.15: Muno appeared in a commercial for the Kia Sorento during Super Bowl XLIV.
  Fact 0.16: Muno's realm resembles the moon, another planet, or a desert.
  Fact 0.17: Muno has a pet horse.
  Fact 0.18: Muno has three stomachs as seen in the X-ray in the Season 1 episode 'Halloween' (#13).
  Fact 0.19: Another X-ray in the Season 1 episode 'Imagine' (#20) shows Muno with one stomach.
  Fact 0.20: Another X-ray in the Season 1 episode 'Imagine' (#20) shows Muno with a normal heart.
  Fact 0.21: Another X-ray in the Season 1 episode 'Imagine' (#20) shows Muno with normal lungs.
  Fact 0.22: Muno's catchphrase is 'Razzle Dazzle'.
  Fact 0.23: Foofa is voiced by Emma Jacobs-Briggs in the U.S.
  Fact 0.24: Foofa is voiced by Teresa Gallagher in the UK.
  Fact 0.25: Foofa is a female flower bubble character.
  Fact 0.26: Foofa is pink and happy.
  Fact 0.27: Foofa likes flowers, rainbows and unicorns.
  Fact 0.28: Foofa's instrument is the tambourine.
  Fact 0.29: Foofa's realm is a spring or summer meadow.
  Fact 0.30: Brobee is voiced by Amos Watene in the U.S.
  Fact 0.31: Brobee is voiced by Simon Feilder in the UK.
  Fact 0.32: Brobee is a small, green monster boy.
  Fact 0.33: Brobee is the baby of the gabbas.
  Fact 0.34: Brobee is the drummer for the Gabba band.
  Fact 0.35: Brobee is one of the characters whose facial expression changes depending on the situation.
  Fact 0.36: Brobee's normal face turns into a frown, and vice versa.
  Fact 0.37: Brobee is often subjected to trying new foods.
  Fact 0.38: Brobee's realm is a vast autumn forest.
  Fact 0.39: It is mentioned that Brobee is four years old.
  Fact 0.40: Toodee is voiced by Erin Pearce in the U.S.
  Fact 0.41: Toodee is voiced by Jonell Elliot in the UK.
  Fact 0.42: Toodee is a blue arctic female cat-dragon.
  Fact 0.43: Toodee loves to have fun.
  Fact 0.44: Toodee has a close bond with Plex.
  Fact 0.45: Toodee is the bassist for the Gabba band.
  Fact 0.46: Toodee resides in a winter arctic realm with icicles.
  Fact 0.47: Plex is voiced by Christian Jacobs in the U.S.
  Fact 0.48: Plex is voiced by Simon Feilder in the UK.
  Fact 0.49: Plex is a magic yellow robot boy.
  Fact 0.50: Plex is the oldest of the gabbas.
  Fact 0.51: Plex is Toodee's love interest.
  Fact 0.52: Plex is portrayed as smart.
  Fact 0.53: Plex is portrayed as the leader of Gabba Land.
  Fact 0.54: Plex usually teaches lessons to his friends.
  Fact 0.55: Plex is a father figure to the gang.
  Fact 0.56: Plex can use his special ray to bring things into existence.
  Fact 0.57: Plex's instrument is the keytar.
  Fact 0.58: Plex has no realm in particular.
  Fact 0.59: Plex seems to have a 'docking station' between Foofa's and Brobee's realms.
  Fact 0.60: In 'Gabbaland Begins', Plex is the last of DJ Lance's original creations.
  Fact 0.61: In 'Gabbaland Begins', Plex comes after Muno, Foofa, Brobee, and Toodee in DJ Lance's original creations.
  Fact 0.62: Brobee is supposedly a four-year-old in the series.
  Fact 0.63: Gooble is voiced by Joel Fox in the U.S.
  Fact 0.64: Gooble is a ghost.
  Fact 0.65: Gooble is always so sad and crying.
  Fact 0.66: Gooble resides in a haunted house.
  Fact 0.67: The haunted house is located in a non-Gabba land place named 'Gooble Land'.
Sentence 1: Hosted by a character named DJ Lance Rock , the series featured a mix of live - action segments featuring cartoonish costumed characters -- Muno ( the red cyclops ) , Foofa ( the pink flower bubble ) , Brobee ( a little hairy green monster ) , Toodee ( the blue cat - dragon ) and Plex ( the magic yellow robot ) -- and many short animated sketches and musical numbers .
  Fact 1.0: The series was hosted by a character named DJ Lance Rock.
  Fact 1.1: The series featured a mix of live-action segments.
  Fact 1.2: The live-action segments featured cartoonish costumed characters.
  Fact 1.3: The series featured many short animated sketches.
  Fact 1.4: The series featured many musical numbers.
  Fact 1.5: Muno is the red cyclops.
  Fact 1.6: Foofa is the pink flower bubble.
  Fact 1.7: Brobee is a little hairy green monster.
  Fact 1.8: Toodee is the blue cat-dragon.
  Fact 1.9: Plex is the magic yellow robot.

Retrieved items:
<item 1>
Yo Gabba Gabba!
Music is ... Awesome ! ( 2009 ) Music is ... Awesome ! Volume 2 ( 2010 ) Music is ... Awesome ! Volume 3 ( 2011 ) Music is ... Awesome ! Volume 4 ( 2012 ) Hey !
( 2017 ) Fantastic Voyages ( 2017 ) ABC for Kids released a CD in 2010 titled Yo Gabba Gabba ! Party In My Tummy . Stage shows ( edit ) The world premiere live
concert tour of Yo Gabba Gabba ! took place in Australia in May 2009 . DJ Lance Rock , Muno , Foofa , Brobee , Toodee and Plex performed in Wollongong ,
Melbourne , Brisbane and Sydney with an indie house - band and secret special guests at each show . Additional tours in the United States and other countries
have been performed throughout 2013 . Shows have been toured including three presented by Kia Motors and a special Christmas one presented by Citi , Just Dance
Kids & Toys for Tots . `` Yo Gabba Gabba ! LIVE ! : There 's a Party in My City ! ''
</item 1>

<item 2>
Yo Gabba Gabba!
Yo Gabba Gabba ! won for the year 2009 and 2010 . In February 2013 , Yo Gabba Gabba ! won two Kidscreen Awards for `` Best Non-Animated or Mixed Series 2013 ''
and `` Best Music 2013 '' In other Media ( edit ) In 2009 , the cast was featured in their own float in the Macy 's Thanksgiving Day Parade . Muno was featured
in a commercial for the Kia Sorento that aired during the 2010 Super Bowl and a subsequent Kia commercials in 2011 , also the character Brobee appeared in a
2011 advertisement for Wonderful Pistachios . The cast appeared in the Big Time Rush episodes `` Big Time Audition '' , `` Big Time Halloween '' and `` Big Time
Cameos . '' Yo Gabba Gabba ! appeared in True Jackson VP in the episode `` Trapped in Paris . '' Garry Lyon , of The Footy Show , an Australian Football League
panel show , performed an interpretive cycle ( Yo Gabba Gazza ! ) based on the Yo Gabba Gabba ! dancing style after losing a humorous bet .
</item 2>

<item 3>
Yo Gabba Gabba!
The toy models of the characters that appeared at the beginning and end of each show were made by Kidrobot . History ( edit ) Yo Gabba Gabba ! was developed by
two Southern California fathers , Christian Jacobs and Scott Schultz , who first started working together as teenagers , producing and directing skateboarding
videos . Their goal was to design a kids ' show that was entertaining while featuring real artists and real performers . Both had no previous experience writing
for television , let alone children 's broadcasting or education . In developing the show they took inspiration from a number of sources including Sesame Street
, The Electric Company , Pee - wee 's Playhouse , as well as Sid and Marty Krofft puppet shows Banana Splits and H.R. Pufnstuf . In 1999 , after becoming
parents , Jacobs and Schultz started playing around with ideas for children 's television and produced a pilot independently financed by small loans from
friends and family . Yo Gabba Gabba ! did not get much attention until it started circulating on the Internet .
</item 3>

<item 4>
Yo Gabba Gabba!
He is also the band 's guitarist . In the episodes `` Family '' , `` Circus '' , and `` Baby '' , his family makes an appearance . During Super Bowl XLIV , he
appeared in a commercial for the Kia Sorento . His realm resembles the moon , another planet , or a desert and he has a pet horse . He has three stomachs as
seen in the X-ray in the Season 1 episode `` Halloween '' ( # 13 ) . However another X-ray in the Season 1 episode `` Imagine '' ( # 20 ) shows him with one
stomach , a normal heart and lungs . His catchphrase is `` Razzle Dazzle '' . Foofa -- ( Voiced by Emma Jacobs - Briggs U.S. , Teresa Gallagher UK ) A female
flower bubble character who 's `` pink and happy . '' She likes flowers , rainbows and unicorns . Her instrument is the tambourine . Her realm is a spring or
summer meadow . Brobee -- ( Voiced by Amos Watene U.S. , Simon Feilder UK ) A small , green monster boy and the baby of the gabbas .
</item 4>

<item 5>
Yo Gabba Gabba!
Trademarks relating to Yo Gabba Gabba ! and its characters are held by GabbaCaDabra , LLC. in partnership with The Magic Store and WildBrain . Contents ( hide )
1 Overview 2 History 3 Production 4 Episode structure 5 The Stars 6 Regular segments 7 Episodes 8 Video releases 9 Soundtrack releases 10 Stage shows 11 Mobile
streaming 12 Critical reception 13 In other media 14 References 15 External links Overview ( edit ) Hosted by a character named DJ Lance Rock , the series
featured a mix of live - action segments featuring cartoonish costumed characters -- Muno ( the red cyclops ) , Foofa ( the pink flower bubble ) , Brobee ( a
little hairy green monster ) , Toodee ( the blue cat - dragon ) and Plex ( the magic yellow robot ) -- and many short animated sketches and musical numbers .
</item 5>

<item 6>
Yo Gabba Gabba!
LIVE ! : There 's a Party in My City ! '' ( 2010 - 2011 ) `` Yo Gabba Gabba ! LIVE ! 2 : It 's Time to Dance ! '' ( 2011 ) `` Yo Gabba Gabba ! LIVE ! 3 : Get
the Sillies Out ! '' ( 2012 ) `` Yo Gabba Gabba ! LIVE ! 4 : A Very Awesome YGG Holiday Show ! '' ( 2014 ) `` Yo Gabba Gabba ! LIVE ! 5 : Music Is Awesome '' (
2015 ) Nick Jr . Australia released a tour in 2009 called Yo Gabba Gabba : LIVE on Stage ! Mobile streaming ( edit ) On March 8 , 2017 , the first season ( 20
episodes ) of the show were made available for streaming on the Noggin video subscription service . The remaining three seasons ( 46 episodes ) will be launched
soon . Critical reception ( edit ) On April 30 , 2008 the television show received a Daytime Emmy nomination for Outstanding Achievement in Costume Design /
Styling .
</item 6>

<item 7>
Yo Gabba Gabba!
( three times by saying `` it 's fun to '' do whatever he is teaching ) in chants , using four repeated steps . ( Season 1 only ) Play Pretend with Muno , in
which Muno encourages viewers to pretend along with him , as he imagines himself as various creatures and objects . ( Season 1 only ) Listen with Toodee , in
which Toodee listens to sounds and encourages the viewer to help her identify them . ( Season 1 only ) Color with Brobee , in which the viewer guesses what
color Brobee is thinking of by the examples he gives . ( Season 1 only ) Play Games with Foofa , in which Foofa solves simple puzzles , such as mazes and
matching games , and encourages the viewer to help her find the solution . ( Season 1 only ) DJ Lance Dance , in which DJ Lance Rock teaches the viewers a
different dance . Funny Faces , in which DJ Lance Rock encourages viewers to make funny faces . Knock - Knock Joke of the Day , a segment where Jack McBrayer
and Paul Scheer tell knock - knock jokes . This segment first appeared in season two .
</item 7>

<item 8>
Yo Gabba Gabba!
did not get much attention until it started circulating on the Internet . Jared Hess , the director of Napoleon Dynamite and Nacho Libre , saw the pilot online
and recommended it to Brown Johnson , the executive vice president and executive creative director of Nickelodeon Preschool . Yo Gabba Gabba ! premiered on
Nickelodeon on August 20 , 2007 . Production ( edit ) The show was produced by The Magic Store and Wild Brain . Yo Gabba Gabba ! airs on the Nick Jr. cable
network in the United States and the Nick Jr. networks in the United Kingdom & Ireland , Italy , France and Australia as well as Treehouse TV network in Canada
, Disney Junior in Latin America and RTE2 on RTÉjr in Ireland . The series premiered August 20 , 2007 on Nickelodeon as part of its Nick Jr. block , and began
broadcasting in reruns from February 23 , 2008 to November 2016 on the Nick Jr . TV channel . The show was not renewed for a fifth season . Episode structure (
edit ) All episodes follow a similar format .
</item 8>

<item 9>
Yo Gabba Gabba!
( 2009 ) Yo Gabba Gabba ! ( 2010 ) Sesame Street ( 2011 ) Switched at Birth ( 2012 ) Bunheads ( 2013 ) The Fosters ( 2014 ) The Fosters ( 2015 ) Daniel Tiger 's
Neighborhood ( 2016 ) Speechless ( 2017 ) MusicBrainz : fd649d06 - c1bc - 4c95 - 8c48 - eb7b91726e65 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Yo_Gabba_Gabba!&oldid=837777521 '' Categories : 2007 American television series debuts 2000s American music
television series 2015 American television series endings 2010s American music television series American children 's musical television series English -
language television programs American television programs featuring anthropomorphic characters American television series with live action and animation
Television series by DHX Media Animated musical television series Nick Jr.
</item 9>

<item 10>
Yo Gabba Gabba!
Fresh Beats Go Gabba Gabba ! '' ( a crossover episode ) the `` Gabba Gang '' gets beamed into the episode by way of a malfunctioned Plex has with robotic
hiccups which was caused by Gearmo : a gear who always causes trouble . Insane Clown Posse recorded a cover of the song Hold Still for the 2012 album Smothered
, Covered & Chunked . The South Park episode `` Taming Strange '' features Foofa becoming a spoof of Miley Cyrus after Kyle 's adopted younger brother , Ike ,
attends a `` Yo Gabba Gabba Live ! '' performance and `` tames Foofa 's strange '' in front of everyone seeing the show . References ( edit ) Jump up ^
Schneider , Michael . `` DHX Media acquires Wildbrain '' . variety.com . Variety . Retrieved 6 March 2016 . Jump up ^ `` OMDC Success Story : DHX Media '' .
Ontario Media Development Corporation .
</item 10>

<item 11>
Yo Gabba Gabba!
Episode structure ( edit ) All episodes follow a similar format . In the opening scene , DJ Lance Rock is shown walking on a plain white background while
holding a gray radio with colorful buttons . He then gets to a table scenery that involves four different colored lands and a gray cloth underneath it . He then
places down the radio , and then he shouts `` YOOOO Gabba Gabba ! '' and opens the radio , and inside it are 5 toy figures : Toodee , Muno , Foofa , Plex , and
Brobee . He places down the figures one - by - one , and then they become alive . The episode features four main segments ( it was shortened to three after the
first season ) that are connected to each other as a plot . They involve DJ Lance and the gabbas doing an activity . After each main segment , a short clip is
shown that shows a kid dancing around . The kid says his or her name , followed by `` I like to dance ! '' . Between the main segments , there is another
segment called `` The Super Music Friends Show '' , which features a performance by a band about the episode 's topic .
</item 11>

<item 12>
Yo Gabba Gabba!
( block ) Nickelodeon on CBS Nickelodeon Book Nickelodeon portal The Aquabats The MC Bat Commander Crash McLarson Jimmy the Robot Ricky Fitness Eagle `` Bones
'' Falconhawk Catboy Prince Adam Ultra Kyu Chainsaw the Prince of Karate The Baron von Tito Studio albums The Return of The Aquabats The Fury of The Aquabats !
The Aquabats vs. the Floating Eye of Death ! Charge ! ! Hi - Five Soup ! EPs Yo ! Check Out This Ride ! EP Radio Down ! Compilation albums Myths , Legends and
Other Amazing Adventures , Vol. 2 Singles `` Super Rad ! '' `` My Skateboard ! '' `` Fashion Zombies ! '' `` Radio Down ! '' `` The Shark Fighter ! '' `` Burger
Rain '' Video albums Serious Awesomeness ! The Aquabats ! Super Show ! Episode list Characters Related articles Discography `` Pool Party ! '' The Sandfleas
GOGO13 Rice Capades Parker Jacobs Welcome to Eltingville Yo Gabba Gabba !
</item 12>

<item 13>
Yo Gabba Gabba!
based on the Yo Gabba Gabba ! dancing style after losing a humorous bet . The choice of the Yo Gabba Gabba ! dance was based on a number of physical
similarities to Brobee , including Bushy Eyebrows and Excessive Androgenic Hair . In the Mad episode `` So You Think You Can Train Your Dragon How to Dance / Yo
Gagga Gagga ! , '' Lady Gaga hosts Yo Gagga Gagga ! featuring her dolls -- Taylor Swift , T - Pain , Miley Cyrus , and Triple H -- and the cast is seen watching
a monster movie at the end . In 2011 , the cast appeared in the Raising Hope episode `` Sabrina Has Money . '' The title of the Futurama episode `` Yo Leela
Leela '' parodies this , as does the show in the episode , known as `` Rumbledy Hump '' . On June 9 , 2012 , The Fresh Beat Band 's 14th episode `` Yo ! Fresh
Beats Go Gabba Gabba ! ''
</item 13>

<item 14>
Yo Gabba Gabba!
is an American live action / puppet educational children 's television show starring five costumed toys come to life and their friend DJ Lance Rock . The series
premiered on Nick Jr . August 20 , 2007 and ended on November 12 , 2015 . There is a single topic in each episode , e.g. `` Adventure '' , `` Friends '' , and
`` Dance '' , through songs and short storylines in the half - hour program . Additionally , the show teaches children life and social skills , such as sharing
and trying new foods . It also encourages viewers to move along with and dance with the characters in the program . The show is noted for its indie - culture
guest stars and bands , and for drawing visual inspiration from 8 - bit video games and H.R. Pufnstuf , among other television shows . Created by Christian
Jacobs ( lead singer of the Aquabats ) and Scott Schultz , the show is written to appeal to children and their parents . The television program has spawned a
touring live stage show , various toys and branded clothing . Trademarks relating to Yo Gabba Gabba !
</item 14>

<item 15>
Yo Gabba Gabba!
Yo Gabba Gabba ! - Wikipedia Yo Gabba Gabba ! Jump to : navigation , search Yo Gabba Gabba ! Yo Gabba Gabba ! title card Genre Educational Created by Christian
Jacobs Scott Schultz Developed by Kay Wilson Stallings Directed by Christian Jacobs Scott Schultz Matt Fackrell Matt Chapman Presented by Lance Robertson Voices
of Adam Delbert Christian Jacobs Amos `` Mossi '' Watene Erin Pearce Emma Jacobs - Briggs Country of origin United States Original language ( s ) English No. of
seasons No. of episodes 66 ( list of episodes ) Production Executive producer ( s ) Michael Polis Jon Berrett Producer ( s ) Justin Lyon Ritamarie Peruggi
Running time 25 minutes Production company ( s ) The Magic Store W ! ldbrain Entertainment Nickelodeon Productions Distributor DHX Media Release Original
network Nickelodeon Nick Jr . Original release August 20 , 2007 ( 2007 - 08 - 20 ) -- November 12 , 2015 ( 2015 - 11 - 12 ) External links Website Yo Gabba
Gabba !
</item 15>

<item 16>
Yo Gabba Gabba!
Other small segments include `` Mark 's Magic Pictures '' and `` Biz 's Beat of the Day '' . Near the end of each episode , DJ Lance and the gabbas do a mix -
like song about what had occurred during the main segments . After it is finished , DJ Lance shouts `` YOOOO Gabba Gabba ! '' once again , and then Brobee ,
Muno , Toodee , Foofa , and Plex turn back into toys . One - by - one , DJ Lance puts them back in the radio , closes the radio , and then walks off carrying it
. The credits then roll . The stars ( edit ) DJ Lance Rock -- ( Portrayed by Lance Robertson U.S. , voice dubbed by Ortis Deley in the UK ) A DJ who is the
narrator and friend of the other characters and the series ' host . Muno -- ( Voiced by Adam Deibert U.S. , Bob Golding UK ) A friendly red cyclops boy . He 's
the tallest , is somewhat clumsy and has a close bond with Foofa ( though she also bonds with Brobee in the same way ) .
</item 16>

<item 17>
Yo Gabba Gabba!
Popular artists who have appeared on the show include Mos Def , Bootsy Collins , Ladytron , The Killers , Enon , The Clientele , Jimmy Eat World , Solange
Knowles , Taking Back Sunday , Datarock , The Aquabats , Devo , Anne Heche , Joy Zipper , Of Montreal , Chromeo , My Chemical Romance , Weezer , Hot Hot Heat ,
The Faint , The Roots , Paul Williams , Mates of State , MGMT , Jack Black , Tony Hawk , Elijah Wood , Peter Bjorn and John , Trunk Boiz , The Shins , The
Aggrolites , The Flaming Lips , Mýa , Biz Markie , Blitzen Trapper , The Ting Tings , Money Mark , Mariachi El Bronx , `` Weird Al '' Yankovic , Erykah Badu ,
and Lil Wayne . Other non-musical celebrity guests to have appeared include Jason Bateman , Andy Samberg , Sarah Silverman , Laila Ali , Bill Hader , and
Anthony Bourdain . Among the varied animation sequences during the show was Super Martian Robot Girl , designed by indie cartoonists Evan Dorkin and Sarah Dyer
.
</item 17>

<item 18>
Yo Gabba Gabba!
Ontario Media Development Corporation . Jump up ^ Garofoli , Joe : `` Preschooler TV goes hip with ' Yo Gabba Gabba ' '' , San Francisco Chronicle , 17 August
2007 Jump up ^ evandorkin : The Last Round - Up ( Pre-TCAF ) Archived January 10 , 2016 , at the Wayback Machine . Jump up ^ `` Christian Jacobs & Scott Schultz
: Co-Creators , Yo Gabba Gabba ! '' ( PDF ) . Wild Brain . Archived from the original ( PDF ) on March 12 , 2012 . Retrieved August 12 , 2013 . Jump up ^
Keveney , Bill . `` ' Yo Gabba Gabba ! ' is monstrous fun for kids , adults '' . USA Today . Retrieved 10 February 2014 . Jump up ^ Frauenfelder , Mark ( June 2
, 2006 ) . `` New kids ' show : Yo Gabba Gabba '' . Boing Boing . Jump up ^ Itzkoff , Dave ( August 12 , 2007 ) .
</item 18>

<item 19>
Yo Gabba Gabba!
He is the drummer for the Gabba band . He is the one of the characters whose facial expression changes depending on the situation ; his normal face turning into
a frown , and vice versa . He is often subjected to trying new foods . His realm is a vast autumn forest . It is mentioned that he is four years old . Toodee --
( Voiced by Erin Pearce U.S. , Jonell Elliot UK ) A blue arctic female cat - dragon who loves to have fun . She has a close bond with Plex and is the bassist
for the Gabba band . She resides in a winter arctic realm , with icicles . Plex -- ( Voiced by Christian Jacobs U.S. , Simon Feilder UK ) A magic yellow robot
boy and the oldest of the gabbas and he is Toodee 's love instest . He is portrayed as being smart and as the leader of Gabba Land . Plex usually teaches
lessons to his friends and is a father figure to the gang . He can also use his special ray to bring things into existence . His instrument is the keytar .
</item 19>

<item 20>
Yo Gabba Gabba!
His instrument is the keytar . He has no realm in particular , though he seems to have a `` docking station '' between Foofa and Brobee 's realms . In ``
Gabbaland Begins '' , Plex is the last in DJ Lance 's original creations after he goes through Muno , Foofa , Brobee , and Toodee , although , Brobee is
supposedly a four - year - old in the series . Gooble - ( Voiced by Joel Fox U.S. ) A ghost who is always so sad and crying . He resides in a haunted house
located in a non-gabba land - place named `` Gooble Land '' . Regular segments ( edit ) Jingles , each episode has animated music videos featuring music by a
guest musician and animation by guest artists , designers , and animators . They often happen after the first segment in an episode . ( One episode does not
have the segment . ) Mark 's Magic Pictures , featuring Mark Mothersbaugh , drawing simple pictures that often come alive at the end of the segment . Biz 's
Beat of the Day , starring Biz Markie , demonstrating new beatboxing beats .
</item 20>
=== END ITEM id=ae83d94e1b5eaac2 ===

=== ITEM id=ed26c8950e4b7207 ===
Gold sentences and facts:
Sentence 0: The provisions relating to the right to property were changed a number of times . The Forty - Fourth Amendment of 1978 deleted the right to property from the list of fundamental rights A new provision , Article 300 - A , was added to the constitution , which provided that `` no person shall be deprived of his property save by authority of law '' . Thus if a legislature makes a law depriving a person of his property , there would be no obligation on the part of the State to pay anything as compensation . The aggrieved person shall have no right to move the court under Article 32 . Thus , the right to property is no longer a fundamental right , though it is still a constitutional right . If the government appears to have acted unfairly , the action can be challenged in a court of law by aggrieved citizens .
  Fact 0.0: The provisions relating to the right to property were changed a number of times.
  Fact 0.1: The Forty-Fourth Amendment of 1978 deleted the right to property from the list of fundamental rights.
  Fact 0.2: A new provision, Article 300-A, was added to the constitution.
  Fact 0.3: Article 300-A provides that no person shall be deprived of his property save by authority of law.
  Fact 0.4: If a legislature makes a law depriving a person of his property, the State has no obligation to pay anything as compensation.
  Fact 0.5: An aggrieved person shall have no right to move the court under Article 32 in that case.
  Fact 0.6: The right to property is no longer a fundamental right.
  Fact 0.7: The right to property is still a constitutional right.
  Fact 0.8: If the government appears to have acted unfairly, the action can be challenged in a court of law by aggrieved citizens.

Retrieved items:
<item 1>
Fundamental rights in India
Jump up ^ Sovereign means possessing supreme or ultimate power . `` in modern democracies the people 's will is in theory sovereign '' synonyms : supreme ,
absolute , unlimited , unrestricted , unrestrained , unbounded , boundless , infinite , ultimate , total , unconditional , full , utter , paramount ; principal
, chief , dominant , predominant Jump up ^ `` What causes judicial delay ? Judgements diluting time frames in Code of Civil Procedure worsen the problem of
adjournments '' . Retrieved 13 September 2017 . Jump up ^ `` Paras 316 and 317 of Kesavananda Bharati v. State of Kerala , ( AIR 1973 SC 1461 ) '' . 1973 .
Retrieved 21 October 2016 . Jump up ^ `` IX Schedule laws open to review '' . 2007 . Retrieved 21 October 2017 . Jump up ^ 44th Amendment Act , 1978 . Jump up ^
Mahapatra , Dhananjay ( 28 February 2009 ) . `` Should right to property return ? '' . The Times of India . Retrieved 8 July 2010 .
</item 1>

<item 2>
Fundamental rights in India
The provisions relating to the right to property were changed a number of times . The Forty - Fourth Amendment of 1978 deleted the right to property from the
list of fundamental rights A new provision , Article 300 - A , was added to the constitution , which provided that `` no person shall be deprived of his
property save by authority of law '' . Thus if a legislature makes a law depriving a person of his property , there would be no obligation on the part of the
State to pay anything as compensation . The aggrieved person shall have no right to move the court under Article 32 . Thus , the right to property is no longer
a fundamental right , though it is still a constitutional right . If the government appears to have acted unfairly , the action can be challenged in a court of
law by aggrieved citizens . The liberalisation of the economy and the government 's initiative to set up special economic zones has led to many protests by
farmers and have led to calls for the reinstatement of the fundamental right to private property .
</item 2>

<item 3>
Fundamental rights in India
It is the principal foundation of all other rights and liberties , and guarantees the following : Equality before law : Article 14 of the constitution
guarantees that all people shall be equally protected by the laws of the country . It means that the State will treat people in the same circumstances alike .
This article also means that individuals , whether citizens of India or otherwise shall be treated differently if the circumstances are different . Social
equality and equal access to public areas : Article 15 of the constitution states that no person shall be discriminated on the basis of religion , race , caste
, sex or place of birth . Every person shall have equal access to public places like public parks , museums , wells , bathing ghats and temples etc . However ,
the State may make any special provision for women and children . Special provisions may be made for the advancements of any socially or educationally backward
class or scheduled castes or scheduled tribes . Equality in matters of public employment : Article 16 of the constitution lays down that the State can not
discriminate against anyone in the matters of employment . All citizens can apply for government jobs . There are some exceptions .
</item 3>

<item 4>
Fundamental rights in India
In 2007 , Supreme Court ruled that there could not be any blanket immunity from judicial review for the laws inserted in the Ninth Schedule . Apex court also
stated it shall examine laws included in the Ninth Schedule after 1973 for any incompatibility with the basic structure doctrine . Amendment to Article 31C (
edit ) Section 4 of the 42nd Amendment , had changed Article 31C of the constitution to accord precedence to the Directive Principles ( earlier applicable only
to clauses b & c of Article 39 ) over the fundamental rights of individuals . In Minerva Mills v. Union of India case , supreme court ruled that the amendment
to the Article 31C is not valid and ultra vires . Right to property ( edit ) The Constitution originally provided for the right to property under Articles 19
and 31 . Article 19 guaranteed to all citizens the right to acquire , hold and dispose of property . Article 31 provided that `` no person shall be deprived of
his property save by authority of law . '' It also provided that compensation would be paid to a person whose property has been taken for public purposes .
</item 4>

<item 5>
Fundamental rights in India
The six fundamental rights recognised by the Indian constitution are the right to equality , right to freedom , right against exploitation , right to freedom of
religion , cultural and educational rights , right to constitutional remedies and right to privacy . The right to equality includes equality before law ,
prohibition of discrimination on grounds of religion , race , caste , gender or place of birth , and equality of opportunity in matters of employment ,
abolition of untouchability and abolition of titles . The right to freedom includes freedom of speech and expression , assembly , association or union or
cooperatives , movement , residence , and right to practice any profession or occupation , right to life and liberty , protection in respect to conviction in
offences and protection against arrest and detention in certain cases . The right against exploitation prohibits all forms of forced labour , child labour and
trafficking of human beings . The right to freedom of religion includes freedom of conscience and free profession , practice , and propagation of religion ,
freedom to manage religious affairs , freedom from certain taxes and freedom from religious instructions in certain educational institutes . Cultural and
educational rights preserve the right of any section of citizens to conserve their culture , language or script , and right of minorities to establish and
administer educational institutions of their choice .
</item 5>

<item 6>
Fundamental rights in India
. The Times of India . Retrieved 8 July 2010 . Jump up ^ `` Court rejects plea to make property a fundamental right '' . The Hindu . Chennai , India . 19
October 2010 . Jump up ^ `` Education is now a fundamental right of every child '' . Hindustan Times . 1 April 2010 . Archived from the original on 9 July 2010
. Retrieved 8 July 2010 . Footnotes ( edit ) Links to related articles ( hide ) Government of India Constitution Constitution Fundamental Rights , Directive
Principles and Fundamental Duties Federalism ( Union List State List Concurrent List ) Executive Union Government Prime Minister ( list ) Cabinet Ministers
President ( list ) Vice President ( list ) Civil Services All India Services ( IAS IFS / IFoS IPS ) Cabinet Secretary Secretaries ( Defence Finance Foreign Home
) State governments Chief Minister ( list ) Chief Secretary Governors ( list ) Legislative Parliament Lok Sabha ( Speaker ) Rajya Sabha ( Chairman ) Vidhan
Sabha Vidhan Parishad Leader of the Opposition Judiciary Supreme Court ( Chief Justice ) High Courts District Courts Retrieved from ``
https://en.wikipedia.org/w/index.
</item 6>

<item 7>
Fundamental rights in India
They are covered in Part III ( Articles 12 to 35 ) of Indian constitution . Contents ( hide ) 1 Genesis 2 Significance and characteristics 3 Right to equality 4
Right to freedom 5 Right against exploitation 6 Right to freedom of religion 7 Right to life 8 Cultural and Educational rights 9 Right to constitutional
remedies 10 Right to Privacy 11 Critical analysis 12 Amendments 13 Fundamental rights not sacrosanct 13.1 Validity of Article 31B 13.2 Amendment to Article 31C
13.3 Right to property 13.4 Right to education 14 See also 15 References 16 Footnotes Genesis ( edit ) The development of constitutionally guaranteed
fundamental human rights in India was inspired by historical examples such as England 's Bill of Rights ( 1689 ) , the United States Bill of Rights ( approved
on 17 September 1787 , final ratification on 15 December 1791 ) and France 's Declaration of the Rights of Man ( created during the revolution of 1789 , and
ratified on 26 August 1789 ) .
</item 7>

<item 8>
Fundamental rights in India
The right to constitutional remedies is present for enforcement of Fundamental Rights . The right to privacy is an intrinsic part of Article 21 that protects
life and liberty of the citizens . Fundamental rights for Indians have also been aimed at overturning the inequalities of pre-independence social practices .
Specifically , they have also been used to abolish untouchability and thus prohibit discrimination on the grounds of religion , race , caste , sex , or place of
birth . They also forbid trafficking of human beings and forced labour ( a crime ) . They also protect cultural and educational rights of religious and
linguistic minorities by allowing them to preserve their languages and also establish and administer their own education institutions . They are covered in Part
III ( Articles 12 to 35 ) of Indian constitution .
</item 8>

<item 9>
Fundamental rights in India
These fundamental rights help not only in protection but also the prevention of gross violations of human rights . They emphasise on the fundamental unity of
India by guaranteeing to all citizens the access and use of the same facilities , irrespective of background . Some fundamental rights apply for persons of any
nationality whereas others are available only to the citizens of India . The right to life and personal liberty is available to all people and so is the right
to freedom of religion . On the other hand , freedoms of speech and expression and freedom to reside and settle in any part of the country are reserved to
citizens alone , including non-resident Indian citizens . The right to equality in matters of public employment can not be conferred to overseas citizens of
India . Fundamental rights primarily protect individuals from any arbitrary state actions , but some rights are enforceable against individuals . For instance ,
the Constitution abolishes untouchability and also prohibits begar . These provisions act as a check both on state action as well as the action of private
individuals . However , these rights are not absolute or uncontrolled and are subject to reasonable restrictions as necessary for the protection of general
welfare . They can also be selectively curtailed .
</item 9>

<item 10>
Fundamental rights in India
72 ∙ 73 ∙ 74 ∙ 75 ∙ 76 ∙ 77 ∙ 78 ∙ 79 ∙ 80 ∙ 81 ∙ 82 ∙ 83 ∙ 84 ∙ 85 ∙ 86 ∙ 87 ∙ 88 ∙ 89 ∙ 90 ∙ 91 ∙ 92 ∙ 93 ∙ 94 ∙ 95 ∙ 96 ∙ 97 ∙ 98 ∙ 99 ∙ 100 ∙ 101 Related
topics ( show ) Union List State List Concurrent List Basic structure doctrine Uniform civil code Fundamental Rights are the basic rights of the people and the
charter of rights contained in Part III ( Article 12 to 35 ) of Constitution of India . It guarantees civil liberties such that all Indians can lead their lives
in peace and harmony as citizens of India .
</item 10>
=== END ITEM id=ed26c8950e4b7207 ===

=== ITEM id=85ac050618b33c1c ===
Gold sentences and facts:
Sentence 0: San Antonio International Airport (IATA: SAT, ICAO: KSAT, FAA LID: SAT) is an international airport located in San Antonio, Texas and serving the Greater San Antonio metropolitan area.
  Fact 0.0: San Antonio International Airport has the IATA code SAT.
  Fact 0.1: San Antonio International Airport has the ICAO code KSAT.
  Fact 0.2: San Antonio International Airport has the FAA LID SAT.
  Fact 0.3: San Antonio International Airport is an international airport.
  Fact 0.4: San Antonio International Airport is located in San Antonio, Texas.
  Fact 0.5: San Antonio International Airport serves the Greater San Antonio metropolitan area.
Sentence 1: Yakutat Airport (IATA: YAK, ICAO: PAYA, FAA LID: YAK) is a state owned, public use airport located three nautical miles (6 km) southeast of the central business district of Yakutat, a city and borough in the U.S. state of Alaska which has no road access to the outside world.
  Fact 1.0: Yakutat Airport has the IATA code YAK.
  Fact 1.1: Yakutat Airport has the ICAO code PAYA.
  Fact 1.2: Yakutat Airport has the FAA LID YAK.
  Fact 1.3: Yakutat Airport is a state owned, public use airport.
  Fact 1.4: Yakutat Airport is located three nautical miles (6 km) southeast of the central business district of Yakutat.
  Fact 1.5: Yakutat is a city and borough in the U.S. state of Alaska.
  Fact 1.6: Yakutat has no road access to the outside world.

Retrieved items:
<item 1>
Kunming Changshui International Airport
Kunming Changshui International Airport (IATA: KMG, ICAO: ZPPP) is the primary airport serving Kunming, the capital of Yunnan Province, China.

 The airport is located 24.5 km northeast of the city center in a graded mountainous area about 2100 m above sea level.

 The airport opened at 08:00 (UTC+8) on June 28, 2012, replacing the old Kunming Wujiaba International Airport, which will be demolished.

 As a gateway to Southeast and South Asia, Changshui Airport is a hub for China Eastern Airlines, Kunming Airlines, Lucky Air, Sichuan Airlines and Ruili
Airlines.
</item 1>

<item 2>
Ta'if Regional Airport
Ta'if Regional Airport (IATA: TIF, ICAO: OETF) is an airport in Ta'if, Saudi Arabia.

 Despite its name, it also offers many international flights as well.

 The airport is located 30 km to the east of Taif and 70 km from Mecca.

 The airport is considered important in Saudi aviation history as it witnessed the first landing of Ibn Saud's plane, founder of the Kingdom.

 It was converted to a regional airport in 2009 when GACA allowed international airlines to operate at the airport as the city's population was increasing and
to reduce pressure on the three main airports at the time.

 Despite being named as a "Regional" airport, the airport actually has international flights destinations in half a dozen countries outside of Saudi Arabia.
</item 2>

<item 3>
Yakutat Airport
Yakutat Airport (IATA: YAK, ICAO: PAYA, FAA LID: YAK) is a state owned, public use airport located three nautical miles (6 km) southeast of the central business
district of Yakutat, a city and borough in the U.S. state of Alaska which has no road access to the outside world.

 Airline service is subsidized by the Essential Air Service program.
</item 3>

<item 4>
Albany International Airport
Albany International Airport (IATA: ALB, ICAO: KALB, FAA LID: ALB) is a public airport seven miles (11 km) northwest of Albany, in Albany County, New York,
United States.

 It is owned by the Albany County Airport Authority.
</item 4>

<item 5>
San Antonio International Airport
San Antonio International Airport (IATA: SAT, ICAO: KSAT, FAA LID: SAT) is an international airport located in San Antonio, Texas and serving the Greater San
Antonio metropolitan area.

 It is located in Uptown Central San Antonio, about 8 miles north of Downtown.

 Its has three runways and covers 2,305 acres (933 ha).

 Its elevation is 809 ft above sea level.

 SAT is a Class C airport.
</item 5>

<item 6>
Grand Forks International Airport
Grand Forks International Airport (IATA: GFK, ICAO: KGFK, FAA LID: GFK) is a public airport five miles (8 km) northwest of Grand Forks, in Grand Forks County,
North Dakota.

 GFK has no scheduled passenger flights out of the country but has an "international" title (like many other airports) because it has customs service for
arrivals from Canada and other countries.
</item 6>

<item 7>
Sharp County Regional Airport
Sharp County Regional Airport (IATA: CKK, ICAO: KCVK, FAA LID: CVK) is a public-use airport in Sharp County, Arkansas, United States.

 It is located three nautical miles (4 mi, 6 km) northeast of the central business district of Ash Flat, Arkansas.

 The airport is owned by the Sharp County Regional Airport Authority.
</item 7>

<item 8>
Grand Forks Municipal Airport
Grand Forks Municipal Airport is a former airport, located within current city limits approximately 3 mi west-northwest of central Grand Forks, North Dakota.

 It was closed shortly after World War II and is now redeveloped as part of the urban area of Grand Forks.
</item 8>

<item 9>
Texas Air &amp; Space Museum
The Texas Air & Space Museum is an aviation museum located near Rick Husband Amarillo International Airport in Amarillo, Texas.

 The museum displays civilian and military aircraft as well as a wide range of air and space artifacts.
</item 9>

<item 10>
San Antonio International
San Antonio International was an American soccer club based in San Antonio, Texas that was a member of the Lone Star Soccer Alliance.
</item 10>

<item 11>
SyberJet Aircraft
SyberJet Aircraft is the manufacturer of the SJ30 light business jet.

 The company's headquarters is in Cedar City, Utah adjacent to the Cedar City Regional Airport with additional engineering offices and manufacturing, service,
repair and fatigue test facilities near and on the San Antonio International Airport in San Antonio, Texas.
</item 11>

<item 12>
Inter Island Airways
Inter Island Airways (also known as "Inter Island Air") is a South Pacific regional airline based in Pago Pago, American Samoa.

 Inter Island Airways operates passenger and cargo flights in and between American Samoa, Independent Samoa and to neighboring Pacific island countries.

 Its main base of operations is at Pago Pago International Airport.
</item 12>

<item 13>
Jekyll Island Airport
Jekyll Island Airport is a small general aviation airport located in Jekyll Island, GA.

 It is around 2 miles away from central Jekyll Island, GA.

 Due to its small runway size and the nearby Brunswick Golden Isles Airport, no commercial airlines fly there, but scenic tours of the island fly from there.

 The airport has 3 based aircraft, and around 74 aircraft operations a day.
</item 13>

<item 14>
Stepanakert Airport
Stepanakert Airport (Armenian: Ստեփանակերտի Օդանավակայան ), is an airport in Khojaly, near Stepanakert, the capital city of the "de facto" independent Republic
of Artsakh (NKR) which is an internationally recognized part of Azerbaijan.

 The airport has been under the control of the Republic of Artsakh since 1992.

 Flights ceased to take place with the escalation of the Nagorno-Karabakh War in 1990.

 As the airport lies within the internationally recognized borders of Azerbaijan, and the current government is unrecognized, there are no codes for the airport
in the official IATA list.
</item 14>

<item 15>
Alutiiq Museum
The Alutiiq Museum or Alutiiq Museum and Archaeological Repository is a non-profit museum and cultural center dedicated to preserving and sharing the cultural
traditions of the Koniag Alutiiq branch of Sugpiaq ~ Alutiiq of the Alaska Native people.

 The museum is a state-of-the-art facility and is located on the first floor of the "Alutiiq Center" of Kodiak, Alaska.

 Alutiiq Museum is one of three museums in Kodiak.

 The museum is the seventh museum in Alaska and the second "tribal museum" in the United States to be accredited.

 The museum provides tours of its exhibits, laboratory and collections storage facilities to educational groups.

 The museum will accept materials relevant to the prehistoric, historic, and contemporary cultural history of the Native peoples who settled the Koniag Alutiiq
Nation.

 Such materials include, but are not limited to, archaeological, ethnological, photographic, film, audio, archival, and natural history specimens.
</item 15>

<item 16>
Texarkana Regional Airport
Texarkana Regional Airport (IATA: TXK, ICAO: KTXK, FAA LID: TXK) , also known as Webb Field, is a public use airport located three nautical miles (6 km)
northeast of the central business district of Texarkana, a city in Miller County, Arkansas, United States.

 It is owned by the Texarkana Airport Authority.

 The airport is located within the city limits of Texarkana, roughly 3 miles east of State Line Avenue.

 The front gate opens to the northwest, at the intersection of Arkansas Boulevard and U.S. Route 67.

 A Union Pacific Railroad line runs parallel to US 67 on the side of the highway facing the airport.

 It is mostly used for general aviation, but is also served by American Eagle.
</item 16>

<item 17>
Salt Lake City International Airport
Salt Lake City International Airport (IATA: SLC, ICAO: KSLC, FAA LID: SLC) is a civil-military airport located about 4 miles west of Downtown Salt Lake City,
Utah in the United States.

 The airport is the closest commercial airport for more than 2.5 million people and is within a 30-minute drive of nearly 1.3 million jobs.
</item 17>

<item 18>
Hoonah Airport
Hoonah Airport (IATA: HNH, ICAO: PAOH, FAA LID: HNH) is a state-owned public-use airport located one nautical mile (2 km) southeast of the central business
district of Hoonah, Alaska.
</item 18>

<item 19>
Rick Husband Amarillo International Airport
Rick Husband Amarillo International Airport (IATA: AMA, ICAO: KAMA, FAA LID: AMA) is a public airport six miles (10 km) east of downtown Amarillo, in Potter and
Randall Counties, Texas, United States.

 The airport was renamed in 2003 after NASA astronaut and Amarillo native Rick Husband, who died in the Space Shuttle "Columbia" disaster in February of that
year.
</item 19>

<item 20>
Pago Pago International Airport
Pago Pago International Airport (IATA: PPG, ICAO: NSTU, FAA LID: PPG) , also known as Tafuna Airport, is a public airport located 7 miles (11.3 km) southwest of
the central business district of Pago Pago, in the village and plains of Tafuna on the island of Tutuila in American Samoa, an unincorporated territory of the
United States.
</item 20>
=== END ITEM id=85ac050618b33c1c ===

=== ITEM id=9a143ac8ebcdc678 ===
Gold sentences and facts:
Sentence 0: The states that have legislatively adopted stand - your - ground laws are Alabama , Alaska , Arizona , Florida , Georgia , Idaho , Indiana , Iowa , Kansas , Kentucky , Louisiana , Michigan , Mississippi , Missouri , Montana , Nevada , New Hampshire , North Carolina , Oklahoma , Pennsylvania , South Carolina , South Dakota , Tennessee , Texas , Utah , West Virginia , and Wyoming .
  Fact 0.0: Alabama has legislatively adopted stand-your-ground laws.
  Fact 0.1: Alaska has legislatively adopted stand-your-ground laws.
  Fact 0.2: Arizona has legislatively adopted stand-your-ground laws.
  Fact 0.3: Florida has legislatively adopted stand-your-ground laws.
  Fact 0.4: Georgia has legislatively adopted stand-your-ground laws.
  Fact 0.5: Idaho has legislatively adopted stand-your-ground laws.
  Fact 0.6: Indiana has legislatively adopted stand-your-ground laws.
  Fact 0.7: Iowa has legislatively adopted stand-your-ground laws.
  Fact 0.8: Kansas has legislatively adopted stand-your-ground laws.
  Fact 0.9: Kentucky has legislatively adopted stand-your-ground laws.
  Fact 0.10: Louisiana has legislatively adopted stand-your-ground laws.
  Fact 0.11: Michigan has legislatively adopted stand-your-ground laws.
  Fact 0.12: Mississippi has legislatively adopted stand-your-ground laws.
  Fact 0.13: Missouri has legislatively adopted stand-your-ground laws.
  Fact 0.14: Montana has legislatively adopted stand-your-ground laws.
  Fact 0.15: Nevada has legislatively adopted stand-your-ground laws.
  Fact 0.16: New Hampshire has legislatively adopted stand-your-ground laws.
  Fact 0.17: North Carolina has legislatively adopted stand-your-ground laws.
  Fact 0.18: Oklahoma has legislatively adopted stand-your-ground laws.
  Fact 0.19: Pennsylvania has legislatively adopted stand-your-ground laws.
  Fact 0.20: South Carolina has legislatively adopted stand-your-ground laws.
  Fact 0.21: South Dakota has legislatively adopted stand-your-ground laws.
  Fact 0.22: Tennessee has legislatively adopted stand-your-ground laws.
  Fact 0.23: Texas has legislatively adopted stand-your-ground laws.
  Fact 0.24: Utah has legislatively adopted stand-your-ground laws.
  Fact 0.25: West Virginia has legislatively adopted stand-your-ground laws.
  Fact 0.26: Wyoming has legislatively adopted stand-your-ground laws.

Retrieved items:
<item 1>
Stand-your-ground law
Although police officers make up for additional homicides , they are justified . These are not classified as murder because the officers are acting in the line
of duty . Police are not required to retreat when acting in the line of duty . A 2015 study found that the adoption of Oklahoma 's stand - your - ground law was
associated with a decrease in residential burglaries , but also that the law had `` the unintended consequence of increasing the number of non-residential
burglaries . '' In 2016 , Mark Gius published a study that found that stand - your - ground laws were not associated with lower crime rates . A widely reported
2016 study in the Journal of the American Medical Association compared homicide rates in Florida following the passage of its `` stand your ground '' self -
defense law to the rates in four control states , New Jersey , New York , Ohio and Virginia , which have no similar laws . It found that the law was associated
with a 24.4 % increase in homicide and a 31.6 % increase in firearm - related homicide , but no change in rates of suicide or suicide by firearm , between 2005
and 2014 .
</item 1>

<item 2>
Stand-your-ground law
Stand - your - ground law - wikipedia Stand - your - ground law Jump to : navigation , search `` Stand your ground '' redirects here . For other uses , see
Stand Your Ground ( disambiguation ) . A stand - your - ground law ( sometimes called `` line in the sand '' or `` no duty to retreat '' law ) is a
justification in a criminal case , whereby defendants can `` stand their ground '' and use force without retreating , in order to protect and defend themselves
or others against threats or perceived threats . An example is where there is no duty to retreat from any place where they have a lawful right to be , and that
they may use any level of force if they reasonably believe the threat rises to the level of being an imminent and immediate threat of serious bodily harm and or
death . One case describes `` the ' stand your ground ' law ... a person has a right to expect absolute safety in a place they have a right to be , and may use
deadly force to repel an unlawful intruder . ''
</item 2>

<item 3>
Stand-your-ground law
`` 5 Disturbing Facts About The State Of Stand Your Ground '' . Retrieved 1 December 2014 . Jump up ^ `` Is There Racial Bias in `` Stand Your Ground '' Laws ?
`` . Jump up ^ Ackermann , Nicole ; Goodman , Melody S. ; Gilbert , Keon ; Arroyo - Johnson , Cassandra ; Pagano , Marcello ( October 2015 ) . `` Race , law ,
and health : Examination of ' Stand Your Ground ' and defendant convictions in Florida '' . Social Science & Medicine . 142 : 194 -- 201 . doi : 10.1016 / j.
socscimed. 2015.08. 012 . Jump up ^ Crane - Murdoch , Sierra ( February 22 , 2013 ) . `` On Indian Land , Criminals Can Get Away With Almost Anything '' . The
Atlantic . Jump up ^ `` The Science of Gun Policy '' . Morral , Andrew R. , Ramchand , Rajeev , Smart , Rosanna , Gresenz , Carole Roan , Cherney , Samantha ,
Nicosia , Nancy . 2018 .
</item 3>

<item 4>
Stand-your-ground law
Vital Statistics , found a significant increase in homicide and injury of whites , especially white males . They also analyzed data from the Health Care
Utilization Project , which revealed significantly increased rates of emergency room visits and hospital discharges related to gun injuries in states which
enacted these laws . In a 2007 National District Attorneys Association symposium , numerous concerns were voiced that the law could increase crime . This
included criminals using the law as a defense for their crimes , more people carrying guns , and that people would not feel safe if they felt that anyone could
use deadly force in a conflict . The report also noted that the misinterpretation of clues could result in use of deadly force when there was , in fact , no
danger . The report specifically notes that racial and ethnic minorities could be at greater risk because of negative stereotypes . Florida 's stand - your -
ground law went into effect on October 1 , 2005 . Florida state representative Dennis Baxley , an author of the law , said that the violent crime rate has
dropped since the enactment of the law , though he said there may be many reasons for the change . Others have argued that the law may lead to an increase in
crime .
</item 4>

<item 5>
Stand-your-ground law
Jump up ^ Eaton , Daysha ( 2013 - 06 - 20 ) . `` Parnell Signs Bills , Resolutions Supporting Gun Rights Alaska Public Media '' . Alaskapublic.org . Retrieved
August 23 , 2014 . ^ Jump up to : Martosko , David ( April 1 , 2012 ) `` ' Stand your ground ' laws not just GOP policy , records show '' The Daily Caller .
Retrieved April 3 , 2012 . Jump up ^ `` Title XLVI Chapter 776 : JUSTIFIABLE USE OF FORCE '' . The 2013 Florida Statutes . The Florida Legislature . Retrieved
April 15 , 2014 . Jump up ^ NRA - ILA . `` NRA - ILA Iowa : Governor Branstad Expands the Second Amendment Rights of Gun Owners Across Iowa '' . NRA - ILA .
Retrieved 2017 - 04 - 14 . Jump up ^ `` States That Have Stand Your Ground Laws '' . FindLaw . Retrieved 6 October 2014 . Jump up ^ Bott , Kurt Erickson ,
Celeste .
</item 5>

<item 6>
Stand-your-ground law
Jump up ^ Coleman , Christina . `` Kill At Will : Stand Your Ground Laws Contribute To 600 Additional Homicides A Year ( DETAILS ) '' . Retrieved 1 December
2014 . Jump up ^ Roberts , Joshua ( Winter 2012 ) . `` Deadly Force and the Right of Self - Defense Stand Your Ground Laws '' . Forensic Examiner -- via
ProQuest . Jump up ^ Chamlin , Mitchell B. ; Krajewski , Andrea E. ( 29 December 2015 ) . `` Use of Force and Home Safety : An Impact Assessment of Oklahoma 's
'' . Deviant Behavior : 1 -- 9 . doi : 10.1080 / 01639625.2015. 1012027 . Jump up ^ Gius , Mark ( September 2016 ) . `` The relationship between stand - your -
ground laws and crime : A state - level analysis '' . The Social Science Journal . 53 ( 3 ) : 329 -- 338 . doi : 10.1016 / j. soscij. 2016.01. 001 .
</item 6>

<item 7>
Stand-your-ground law
Contents ( hide ) 1 United States 1.1 Laws 1.2 Controversy 1.3 Racial disparity 1.4 Crime 2 Other jurisdictions 2.1 England and Wales 2.2 Czech Republic 2.3
Germany 2.4 Ireland 3 See also 4 References 5 Further reading United states ( edit ) Laws ( edit ) Stand your ground law by US jurisdiction Stand - your -
ground law Stand - your - ground in practice Stand - your - ground from within one 's vehicle Castle doctrine only ; duty to retreat in public Duty to retreat
The states that have legislatively adopted stand - your - ground laws are Alabama , Alaska , Arizona , Florida , Georgia , Idaho , Indiana , Iowa , Kansas ,
Kentucky , Louisiana , Michigan , Mississippi , Missouri , Montana , Nevada , New Hampshire , North Carolina , Oklahoma , Pennsylvania , South Carolina , South
Dakota , Tennessee , Texas , Utah , West Virginia , and Wyoming . The states that have adopted stand - your - ground in practice , either through case law /
precedent , jury instructions or by other means , are California , Colorado , Illinois , New Mexico , Oregon , Virginia , and Washington .
</item 7>

<item 8>
Stand-your-ground law
2016.01. 001 . ^ Jump up to : `` Misleading Journal of the American Medical Association research about Florida 's Stand Your Ground Law - Crime Prevention
Research Center '' . Crime Prevention Research Center . 2016 - 11 - 28 . Retrieved 2017 - 01 - 11 . Jump up ^ Humphreys , David K. ; Gasparrini , Antonio ;
Wiebe , Douglas J. `` Evaluating the Impact of Florida 's `` Stand Your Ground '' Self - defense Law on Homicide and Suicide by Firearm `` . JAMA Internal
Medicine . doi : 10.1001 / jamainternmed. 2016.6811 . Jump up ^ `` A study by the Journal of the American Medical Association suggests stand - your - ground
laws result in more fatal shootings '' . The Economist . Retrieved 2017 - 01 - 11 . Jump up ^ Branca , Andrew . `` What to Make of the New Study of Florida 's '
Stand Your Ground ' Law '' . National Review . Retrieved 2016 - 11 - 18 .
</item 8>

<item 9>
Stand-your-ground law
Before passage of the law , Miami police chief John F. Timoney called the law unnecessary and dangerous in that `` ( w ) hether it 's trick - or - treaters or
kids playing in the yard of someone who does n't want them there or some drunk guy stumbling into the wrong house , you 're encouraging people to possibly use
deadly physical force where it should n't be used . '' This goes against the counter argument stating that implementing a duty - to - retreat places the safety
of the criminal above a victim 's own life . In Florida , a task force examining the law heard testimony that the law is `` confusing '' . Those testifying to
the task force include Buddy Jacobs , a lawyer representing the Florida Prosecuting Attorney 's Association . Jacobs recommended the law 's repeal , feeling
that modifying the law would not fix its problems . Florida governor Rick Scott plans his own investigation into the law .
</item 9>

<item 10>
Stand-your-ground law
At English common law there is no duty to retreat before a person may use reasonable force against an attacker , nor need a person wait to be attacked before
using such force , but one who chooses not to retreat , when retreat would be a safe and easy option , might find it harder to justify his use of force as '
reasonable ' . Any force used must be reasonable in the circumstances as the person honestly perceived them to be , after making allowance for the fact that
some degree of excess force might still be reasonable in the heat of the moment . It was once thought that in ' householder defence ' cases , excessive force
would be regarded as unreasonable only if `` grossly disproportionate '' , but that view has twice been rejected by the courts . Grossly disproportionate force
can never be reasonable , but lesser force might or might not be , depending on the circumstances . In R v Ray ( 2017 ) the Lord Chief Justice , giving the
judgment of the Court of Appeal , said : `` If there is a threat of confrontation in the street , then the option to retreat may be important in determining
whether the use of any force was reasonable .
</item 10>

<item 11>
Stand-your-ground law
See also ( edit ) Jury nullification Proxemics , the study of human use of space and the effects that population density has on behavior , communication , and
social interaction Restorative justice References ( edit ) ^ Jump up to : Dawkins v. State , 252 P. 3d 214 ( Okla . 2011 ) Jump up ^ Randall , Mark ; DeBoer ,
Hendrick ( April 24 , 2012 ) . `` The Castle Doctrine and Stand - Your - Ground Law '' . Jump up ^ `` Duty to Retreat '' . Wikipedia . Jump up ^ Florida
Statutes Title XLVI Chapter 776 Jump up ^ Ala . Code 13A - 3 - 23 ( b ) : `` A person who is justified under subsection ( a ) in using physical force ,
including deadly physical force , and who is not engaged in an unlawful activity and is in any place where he or she has the right to be has no duty to retreat
and has the right to stand his ground . '' Jump up ^ Eaton , Daysha ( 2013 - 06 - 20 ) .
</item 11>

<item 12>
Stand-your-ground law
Justification using stand - your - ground laws may be limited when `` ( the defendant ) was engaged in illegal activities and not entitled to benefit from
provisions of the ' stand your ground ' law '' . This may be the case even if the illegal conduct the defendant was engaged in had nothing to do with the threat
which instigated his use of deadly force . For instance , using an illegally obtained weapon in self defense to avoid being robbed and beaten is not justified
by this law . The castle doctrine is a common law doctrine stating that persons have no duty to retreat in their home , or `` castle '' , and may use reasonable
force , including deadly force , to defend their property , person , or another . Outside of the abode , however , a person has a duty to retreat , if possible
, before using deadly force . Castle doctrine and `` stand - your - ground '' laws are acceptable defenses for people who have been charged with criminal
homicide . At common law , self - defense claims are not valid if the defendant could have safely retreated from danger ( duty to retreat ) . The castle
doctrine is an exception to this .
</item 12>

<item 13>
Stand-your-ground law
Florida governor Rick Scott plans his own investigation into the law . In a July 16 , 2013 speech in the wake of the jury verdict acquitting George Zimmerman of
charges stemming from the shooting death of Trayvon Martin , Attorney General Eric Holder criticized stand - your - ground laws as `` senselessly expand ( ing )
the concept of self - defense and sow ( ing ) dangerous conflict in our neighborhoods . '' The defendant , George Zimmerman , claims he was restrained at the
time of the shooting , thus allowing no option for retreat and making ' stand your ground ' irrelevant to the case . Florida 's legislature is currently
considering a bill that would allow people to show a gun or fire a warning shot during a confrontation without drawing a lengthy prison sentence . There is a
bill moving through Republican legislature that would require the prosecution to prove that the defendant 's use of self - defense is not valid . If this passes
, prosecutors will have to try a case twice at a hearing and a trial which would make it easier for defendants to argue against prosecution on the basis of
their fears .
</item 13>

<item 14>
Stand-your-ground law
The castle doctrine is an exception to this . It gives immunity from liability to individuals who acted in self - defense in the home even if they could have
safely retreated from the threat and failed to do so . The duty to retreat is a legal requirement in some jurisdictions that a threatened person can not stand
one 's ground and apply lethal force in self - defense , but must retreat to a place of safety instead . Deadly force or lethal force is force with the intent
of serious bodily injury or death to another person . In most jurisdictions it is only accepted under conditions of extreme necessity and last resort . Stand -
your - ground laws eliminate the retreat requirement at any location the defendant has a legal right to be , though this varies from state to state .
</item 14>

<item 15>
Stand-your-ground law
p. 123 . ISBN 3 - 17 - 018395 - 8 . Jump up ^ Heinrich , Bernd ( 2005 ) . Strafrecht - Allgemeiner Teil I ( in German ) . Stuttgart : Kohlhammer . p. 126 . ISBN
3 - 17 - 018395 - 8 . Jump up ^ `` Notwehrexzess '' . Further reading ( edit ) Palmer , Brian ( July 16 , 2013 ) . `` Do Other Countries Have ' Stand Your
Ground ' Laws ? Or do they require you to slowly back away ? '' . Slate . The Slate Group . Retrieved May 26 , 2014 . Lithwick , Dahlia ( February 25 , 2014 ) .
`` ' Stand Your Ground ' Nation : America used to value the concept of retreat . Now we just shoot '' . Slate . The Slate Group . Retrieved May 26 , 2014 .
</item 15>

<item 16>
Stand-your-ground law
smartgunlaws.org . Retrieved 2017 - 01 - 12 . Jump up ^ Penal Code § § 197 , 198.5 , Legislative Counsel , State of California , retrieved April 3 , 2012 Jump
up ^ `` CALCRIM No. 505 . Justifiable Homicide '' . CaliforniaJuryInstructions.Net . January 2006 . Retrieved April 3 , 2012 . Jump up ^ People v. Toler , 9 P.
3d 341 ( Colo . 2000 ) Jump up ^ Cassels v. People , 92 P. 3d 951 ( Colo . 2004 ) Jump up ^ `` Virginia Concealed Carry Permit Information '' . USA Carry .
Retrieved September 10 , 2013 . ^ Jump up to : `` Florida ' Stand Your Ground ' law could complicate Trayvon Martin teen shooting case '' . MSNBC . March 20 ,
2012 . Retrieved March 21 , 2012 . Jump up ^ `` Deaths Nearly Triple Since ' Stand Your Ground ' Enacted '' . CBS Miami .
</item 16>

<item 17>
Stand-your-ground law
Others have argued that the law may lead to an increase in crime . Violent crime data for 1995 -- 2015 has been published by the Florida Department of Law
Enforcement . In 2012 , a study was published which found that after the Joe Horn shooting controversy in 2007 publicized Texas ' stand - your - ground law ,
burglaries decreased significantly in Houston , but not in Dallas , over a 20 - month period . A 2013 study in the Journal of Human Resources claims that Stand
Your Ground laws in states across the U.S. contribute to 600 additional homicides a year . According to Mark Hoestra , co-author of the study : `` We asked what
happened to homicide rates in states that passed these laws between 2000 and 2010 , compared to other states over the same time period . We found that homicide
rates in states with a version of the Stand Your Ground law increased by an average of 8 percent over states without it -- which translates to roughly 600
additional homicides per year . These homicides are classified by police as criminal homicides , not as justifiable homicides . '' Although police officers make
up for additional homicides , they are justified .
</item 17>

<item 18>
Stand-your-ground law
Retrieved July 16 , 2013 . Jump up ^ Jacob Sullum ( 2013 - 07 - 15 ) . `` Zimmerman 's Prosecutors Did Not Think They Were Trying a ' Stand Your Ground ' Case -
Hit & Run '' . Reason.com . Retrieved August 23 , 2014 . Jump up ^ Fair , Madison . `` Dare defend : standing for stand your ground '' . Law and Psychology
Review . 38 . access - date = requires url = ( help ) Jump up ^ `` '' Stand Your Ground ' Could Get Worse `` . The New York Times . March 9 , 2017 . ^ Jump up
to : `` Florida 's stand your ground law '' . Tampa Bay Times . December 23 , 2013 . Retrieved July 14 , 2014 . ^ Jump up to : Hundley , Kris ; Martin , Susan
Taylor ; Humburg , Connie ( June 1 , 2012 ) . `` Florida ' stand your ground ' law yields some shocking outcomes depending on how law is applied '' . Tampa Bay
Times .
</item 18>

<item 19>
Stand-your-ground law
States that have adopted stand - your - ground , but limit it to only when a person is within their vehicle , are North Dakota , Ohio , and Wisconsin . The
states that have castle doctrine only with the duty to retreat in public are Arkansas , Connecticut , Delaware , Maine , Maryland , Massachusetts , Minnesota ,
Nebraska , New York , New Jersey , and Rhode Island . This means that people can use deadly force in their home , car , or other form of abode but have to
retreat in public . Controversy ( edit ) Stand - your - ground laws are frequently criticized and called `` shoot first '' laws by critics , including the Brady
Campaign to Prevent Gun Violence . In Florida , self - defense claims tripled in the years following enactment . The law 's critics argue that Florida 's law
makes it very difficult to prosecute cases against individuals who shoot others and then claim self - defense . The shooter can argue that he felt threatened ,
and in most cases , the only witness who could have argued otherwise is the deceased .
</item 19>

<item 20>
Stand-your-ground law
CBS Miami . 2011 - 03 - 20 . Retrieved March 23 , 2012 . Jump up ^ Goodnough , Abby . `` Florida Expands Right to Use Deadly Force in Self - Defense '' . The
New York Times . nytimes.com . Retrieved March 23 , 2012 . Jump up ^ Goodman , Howard . `` NRA 's Behind - the - Scenes Campaign Encouraged ' Stand Your Ground
' Adoption '' . Florida Center for Investigative Reporting . fcir.org . Retrieved March 23 , 2012 . Jump up ^ Carmon , Irin ( March 20 , 2014 ) . `` Can Women
Stand Their Ground ? Depends On the Target '' . MSNBC . ^ Jump up to : `` Trayvon Martin case : Florida task force told ' stand your ground ' law confusing '' .
TheGrio. April 6 , 2012 . Retrieved April 6 , 2012 . Jump up ^ Holder , Eric . `` Remarks as Prepared for Delivery by Attorney General Eric Holder at the NAACP
Annual Convention '' ( PDF ) .
</item 20>
=== END ITEM id=9a143ac8ebcdc678 ===
