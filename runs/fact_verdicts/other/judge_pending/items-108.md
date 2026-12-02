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

=== ITEM id=5897179c431875d5 ===
Gold sentences and facts:
Sentence 0: Taron Egerton as Johnny , a teenage gorilla who wants to sing , though his father would rather have him follow his criminal footsteps .
  Fact 0.0: Taron Egerton plays Johnny.
  Fact 0.1: Johnny is a teenage gorilla.
  Fact 0.2: Johnny wants to sing.
  Fact 0.3: Johnny's father would rather have him follow his criminal footsteps.

Retrieved items:
<item 1>
Sing (2016 American film)
The animation was created entirely in France by Illumination MacGuff . Soundtrack ( edit ) Main article : Sing : Original Motion Picture Soundtrack A soundtrack
album for the film was released on December 21 , 2016 . Release ( edit ) The almost complete film was screened as a work in progress beginning September 11 ,
2016 at the Toronto International Film Festival . Universal Studios released the film on December 21 , 2016 . Home Media ( edit ) Sing was released on Blu - ray
, Blu - ray 3D , Ultra HD Blu - ray and DVD on March 21 , 2017 . It includes three short films : Gunter Babysits , Love at First Sight , and Eddie 's Life Coach
. In Gunter Babysits , Gunter offers to watch over Rosita and Norman 's piglets while they are away as he works to prove himself to be a good babysitter . In
Love at First Sight , Johnny sets Miss Crawly up with an online dating website where she manages to score a date with a lizard named Herman .
</item 1>

<item 2>
Sing (2016 American film)
Despite an interruption by Judith , Ash sings her original rock song `` Set It All Free . '' Mike returns to the show and sings Frank Sinatra 's `` My Way . ''
Meena finally overcomes her fears and sings Stevie Wonder 's `` Do n't You Worry ' bout a Thing , '' which literally brings down the house . The show becomes a
success and impresses Nana , who was in the audience . Nana buys the lot and the theater is rebuilt and reopened . Voice cast ( edit ) Matthew McConaughey ,
Reese Witherspoon , Scarlett Johansson , Tori Kelly , Taron Egerton , and Nick Kroll at the film 's premiere at the Toronto International Film Festival .
Matthew McConaughey as Buster Moon , an optimistic koala who plans to save his theater from closure by holding a singing competition . Reese Witherspoon as
Rosita , a pig who gave up her teenage music dreams to become a devoted wife to Norman , and mother to their 25 piglets . Seth MacFarlane as Mike , an arrogant
street musician mouse with a big Frank Sinatra-esque voice .
</item 2>

<item 3>
Sing (2016 American film)
Jump up ^ Brian Truitt ( December 20 , 2016 ) . `` Review : Animated ' Sing ' is a poppy treat ( and Matthew McConaughey sings ! ) '' . USA Today . Retrieved
March 19 , 2017 . Jump up ^ Katie Walsh ( December 20 , 2016 ) . `` Packed with pop tunes , ' Sing ' discovers the simple fun in putting on a show '' . Los
Angeles Times . Retrieved March 19 , 2017 . Jump up ^ Bill Goodykoontz ( December 21 , 2016 ) . `` ' Sing ' has too much filler , not enough hits '' . The
Arizona Republic . Retrieved March 19 , 2017 . Jump up ^ `` TIFF 2016 : Sing Review - HeyUGuys '' . Retrieved September 21 , 2016 . Jump up ^ Peter Debruge (
September 11 , 2016 ) . `` Film Review : ' Sing ' '' . Variety . Retrieved March 19 , 2017 .
</item 3>

<item 4>
Sing (2016 American film)
Seuss ' The Grinch ( 2018 ) Franchises Despicable Me ( 2010 -- present ) People Chris Meledandri See also Despicable Me Minion Mayhem Mac Guff Illumination Mac
Guff Films directed by Garth Jennings The Hitchhiker 's Guide to the Galaxy ( 2005 ) Son of Rambow ( 2007 ) Sing ( 2016 ) 2010s portal Cartoon portal Animation
portal Film in the United States portal Retrieved from `` https://en.wikipedia.org/w/index.php?title=Sing_(2016_American_film)&oldid=837851173 '' Categories :
2016 films English - language films 2016 3D films 2016 computer - animated films 2010s American animated films 2010s musical comedy films American children 's
animated comedy films American computer - animated films American musical comedy films American films Animated films about animals Films about competitions
Films set in a theatre Films featuring anthropomorphic characters Films directed by Garth Jennings Jukebox musical films Illumination Entertainment animated
films Universal Pictures films Universal Pictures animated films Hidden categories : Pages using multiple image with manual scaled images Pages using div col
without cols and
</item 4>

<item 5>
Sing (2016 American film)
Scarlett Johansson as Ash , a teenage porcupine punk rocker who takes part in an alternative - rock music duo with her boyfriend Lance . John C. Reilly as Eddie
Noodleman , a sheep and Buster 's friend who doubts the future of the theater . Tori Kelly as Meena , a teenage elephant with an exquisite singing voice and
severe stage fright . Taron Egerton as Johnny , a teenage gorilla who wants to sing , though his father would rather have him follow his criminal footsteps .
Jennifer Saunders as Nana Noodleman , a sheep and Eddie 's grandmother who was a singer in her glory days . Jennifer Hudson as Young Nana Garth Jennings as Miss
Crawly , an elderly iguana with a glass eye who is Buster 's administrative assistant . Peter Serafinowicz as Big Daddy , a gorilla gang leader who wants his
son Johnny to follow in his crime business . Nick Kroll as Gunter , a passionate dancing pig who is partnered with Rosita for the show . Beck Bennett as Lance ,
a porcupine and Ash 's boyfriend .
</item 5>

<item 6>
Sing (2016 American film)
In Eddie 's Life Coach , Eddie 's mother sets Eddie up for a digital training seminar where he will be assigned to a dachshund named Garry `` The Winner ''
Wishman . Reception ( edit ) Box office ( edit ) Sing grossed $270.3 million in the United States and Canada , and $363.8 million in other territories , for a
worldwide total of $634.1 million , against a production budget of $75 million . Deadline.com calculated the net profit of the film to be $194.2 million , when
factoring together all expenses and revenue for the film , making it the 7th most profitable release of 2016 . In North America , the film opened alongside
Passengers and Assassin 's Creed , and was expected to gross around $70 million from 4,022 theaters over its first six days of release . The film made $1.7
million during its Tuesday night previews . It went on to gross $35.2 million in its opening weekend ( a six - day total of $75.5 million ) , finishing second
at the box office behind Rogue One : A Star Wars Story , which was in its second week .
</item 6>

<item 7>
Sing (2016 American film)
USA Today . Retrieved November 11 , 2015 . ^ Jump up to : Hopewell , John ( June 17 , 2015 ) . `` Annecy : Chris Meledandri on Matthew McConaughey as a Koala
Legit Theater Owner , ' The Grinch ' '' . Variety . Retrieved August 3 , 2015 . ^ Jump up to : Trumbore , Dave ( November 11 , 2015 ) . `` Meet the Animated
Animals of Illumination Entertainment 's 2016 Musical Comedy , ' Sing ' '' . Collider . Retrieved November 12 , 2015 . Jump up ^ Buxton , Adam ( April 14 , 2016
) . `` EP. 16 - Pub Walk With Garth Jennings '' . soundcloud.com . Retrieved April 17 , 2016 . Jump up ^ Yuen , Jenny ( September 11 , 2016 ) . `` TIFF 2016 :
Matthew McConaughey optimistic about ' Sing ' '' . Toronto Sun . Retrieved September 12 , 2016 .
</item 7>

<item 8>
Graph query row:
film: Sing
johnny: Johnny
johnny_type: ['__KGBuilder__', '__Entity__', 'Thing']
film_relationship: RELATED_TO
voice_actor: Taron Egerton
actor_relationship: RELATED_TO
role: None
context: None
fact: None
</item 8>

<item 9>
Sing (2016 American film)
Accolades ( edit ) List of awards and nominations Award Date of ceremony Recipient ( s ) Result Ref ( s ) AARP Annual Movies for Grownups Awards February 6 ,
2017 Best Movie for Grownups who Refuse to Grow Up Sing Nominated Annie Awards February 4 , 2017 Outstanding Achievement , Music in an Animated Feature
Production Joby Talbot Golden Globe Awards January 8 , 2017 Best Animated Feature Film Sing Best Original Song `` Faith '' -- Ryan Tedder , Stevie Wonder and
Francis Farewell Starlite Hollywood Music in Media Awards November 17 , 2016 Best Song -- Animated Film Best Soundtrack Album Sing : Original Motion Picture
Soundtrack Outstanding Music Supervision -- Film Jojo Villanueva Won Nickelodeon Kids ' Choice Awards March 11 , 2017 Favorite Animated Movie Sing Nominated
Favorite Voice From an Animated Movie Reese Witherspoon Most Wanted Pet Favorite Soundtrack Sing Saturn Awards June 28 , 2017 Best Animated Film Nominated
Sequel ( edit ) Universal and Illumination have announced plans for a sequel , tentatively titled Sing 2 , slated for December 25 , 2020 .
</item 9>

<item 10>
Sing (2016 American film)
`` ' La La Land ' Scores Three Hollywood Music in Media Nominations '' . Variety . Retrieved November 3 , 2016 . Jump up ^ `` Justin Timberlake and Kevin Hart
Lead Nickelodeon 's Kids ' Choice Awards Nominations '' . Variety . February 24 , 2017 . Retrieved February 24 , 2017 . Jump up ^ McNary , Dave ( March 2 , 2017
) . `` Saturn Awards Nominations 2017 : ' Rogue One , ' ' Walking Dead ' Lead '' . Variety . Retrieved March 3 , 2017 . Jump up ^ Kilday , Gregg ( January 25 ,
2017 ) . `` ' Sing ' Sequel Coming From Illumination and Universal '' . The Hollywood Reporter . Retrieved January 25 , 2017 .
</item 10>

<item 11>
Sing (2016 American film)
It 's a tale that might not be particularly thought - provoking but sure is toe - tapping . '' In her review for the Los Angeles Times , Katie Walsh called Sing
, `` a cute movie with genuinely funny moments ( keep an eye out for the koala car wash ) , and some great tunes to boot . '' The Arizona Republic 's Bill
Goodykoontz was rather mixed about the movie in his review and overall said , `` Sing is like an album with a good song here and there , but too much filler and
not enough hits . '' Reviewing the version of the film screened at the Toronto International Film Festival , Stefan Pape of the British website HeyUGuys gave
the film a mixed review of 2 / 5 , stating that `` Garth Jennings 's Sing effectively acknowledges early on that it 's following a completely unoriginal formula
, and yet carries on regardless . '' While Peter Debruge of Variety , who also saw the film during the same festival , did not find the subplots to have any ``
profound life lessons , '' he overall praised Jennings ' direction , the cast 's voice performances and the film 's silliness .
</item 11>

<item 12>
Sing (2016 American film)
Toronto Sun . Retrieved September 12 , 2016 . Jump up ^ `` Sing - Full Cast and Credits '' . Hollywood.com . Retrieved November 30 , 2016 . Jump up ^ Weintraub
, Steve ' Frosty ' ( 2016 - 12 - 19 ) . `` Garth Jennings on Getting Edgar Wright and Wes Anderson to Provide Voices in ' Sing ' '' . Collider . Retrieved 2017
- 11 - 09 . Jump up ^ `` ' Despicable Me 3 ′ Set For June 2017 Release ; ' Dr. Seuss ' How The Grinch Stole Christmas ' Arrives Five Months Later '' . Deadline
. January 15 , 2014 . Retrieved January 16 , 2014 . Jump up ^ Hopewell , John ( January 8 , 2014 ) . `` France Fights Bidding War to Lure Hollywood Filmmakers
'' . Variety . Retrieved January 9 , 2014 . Universal now has `` Max '' and `` Lunch '' set up at Illumination MacGuff .
</item 12>

<item 13>
Sing (2016 American film)
Sing ( 2016 American film ) - wikipedia Sing ( 2016 American film ) Jump to : navigation , search Sing Theatrical release poster Directed by Garth Jennings
Produced by Chris Meledandri Janet Healy Written by Garth Jennings Starring Matthew McConaughey Reese Witherspoon Seth MacFarlane Scarlett Johansson John C.
Reilly Taron Egerton Tori Kelly Music by Joby Talbot Edited by Gregory Perler Production company Illumination Entertainment Distributed by Universal Pictures
Release date September 11 , 2016 ( 2016 - 09 - 11 ) ( TIFF ) December 21 , 2016 ( 2016 - 12 - 21 ) ( United States ) Running time 108 minutes Country United
States Language English Budget $75 million Box office $634.1 million Sing is a 2016 American computer - animated musical comedy - drama film produced by
Illumination Entertainment .
</item 13>

<item 14>
Sing (2016 American film)
After discovering Lance with a new girlfriend and evicting them from her apartment , Ash is devastated and can no longer sing her assigned song , Carly Rae
Jepsen 's `` Call Me Maybe . '' Johnny is torn between having to help his father as the driver of a getaway car in a heist and making the practices . When he
tries to do both , he does not show up for the planned pickup in time , and his father and his gang are arrested . Meena does not get any help in overcoming her
stage fright , and Mike , certain that the prize money is as good as his , buys a fancy car to impress a female mouse , and then swindles a group of bears in a
card game at a nightclub . The day of the screening , the bears interrupt the show , demanding the money from Mike , who in turn , points to Buster . The bears
open the chest containing the prize money , but it is nowhere near $100,000 . The glass tank full of luminescent squids that Buster got to light up the theater
breaks under all their weight , flooding the theater , which then comes crashing down .
</item 14>

<item 15>
Sing (2016 American film)
References ( edit ) ^ Jump up to : Felperin , Leslie ( September 11 , 2016 ) . `` ' Sing ' : Film Review '' . The Hollywood Reporter . Retrieved September 12 ,
2016 . ^ Jump up to : `` Sing ( 2016 ) '' . Box Office Mojo . Retrieved July 10 , 2017 . ^ Jump up to : Kit , Borys ( January 14 , 2015 ) . `` Matthew
McConaughey to Star in Illumination Animated Film ( Exclusive ) '' . The Hollywood Reporter . Retrieved August 3 , 2015 . Jump up ^ Amidi , Amid ( September 9 ,
2016 ) . `` A Complete List of Every Song in Illumination 's ' Sing ' '' . Cartoon Brew . Retrieved December 28 , 2016 . ^ Jump up to : Truitt , Brian (
November 10 , 2015 ) . `` Sneak peek : A-list animals ' SING ' together '' . USA Today . Retrieved November 11 , 2015 .
</item 15>

<item 16>
Sing (2016 American film)
Production ( edit ) In January 2014 , it was announced that Garth Jennings would write and direct an animated comedy film for Universal Pictures and
Illumination Entertainment , about `` courage , competition and carrying a tune , '' which was originally titled Lunch , and then retitled as Sing . On January
14 , 2015 , Matthew McConaughey was cast in the film 's lead voice role . Chris Meledandri and Janet Healy produced the film . On June 17 , 2015 , it was
confirmed that McConaughey 's character is named Buster and that John C. Reilly would voice Eddie , a sheep and Buster 's best friend . In November 2015 , it
was announced that Reese Witherspoon , Seth MacFarlane , Scarlett Johansson , Tori Kelly and Taron Egerton had joined the cast of the film . The film features
65 pop songs , the rights to which cost 15 percent of the film 's $75 million budget . The animation was created entirely in France by Illumination MacGuff .
</item 16>

<item 17>
Sing (2016 American film)
It was directed and written by Garth Jennings , co-directed by Christophe Lourdelet and starring the voices of Matthew McConaughey , Reese Witherspoon , Seth
MacFarlane , Scarlett Johansson , John C. Reilly , Taron Egerton , and Tori Kelly . The film is about a group of anthropomorphic animals that enter a singing
competition , hosted by a koala hoping to save his theater . The film includes more than 60 songs from famous artists and also has an original song by Stevie
Wonder and Ariana Grande called `` Faith , '' which was nominated for a Golden Globe . It screened on the Toronto International Film Festival on September 11 ,
2016 , premiered at Microsoft Theater on December 3 , 2016 and was released in the United States on December 21 , 2016 , by Universal Pictures . The film
received generally positive reviews and grossed $634 million worldwide . Along with The Secret Life of Pets , it marked the first time that Illumination
Entertainment released two feature films in the same year . A sequel , entitled Sing 2 , has been announced for a release on December 25 , 2020 .
</item 17>

<item 18>
Sing (2016 American film)
The Hollywood Reporter . Retrieved January 25 , 2017 . External links ( edit ) Find more aboutSing ( 2016 American film ) at Wikipedia 's sister projects Media
from Wikimedia Commons Quotations from Wikiquote Data from Wikidata Official website Sing on IMDb Sing at The Big Cartoon DataBase Illumination Entertainment
Feature films Released Despicable Me ( 2010 ) Hop ( 2011 ) Dr. Seuss ' The Lorax ( 2012 ) Despicable Me 2 ( 2013 ) Minions ( 2015 ) The Secret Life of Pets (
2016 ) Sing ( 2016 ) Despicable Me 3 ( 2017 ) Upcoming Dr.
</item 18>

<item 19>
Sing (2016 American film)
Universal now has `` Max '' and `` Lunch '' set up at Illumination MacGuff . Jump up ^ Kilday , Gregg ( December 9 , 2016 ) . `` Illumination 's Chris
Meledandri Talks Success Secrets , Rumors He 'll Head DreamWorks '' . The Hollywood Reporter . Retrieved January 22 , 2017 . Jump up ^ Keslassy , Elsa ( 2
December 2016 ) . `` Oscar 's French Animation Connection Draws on Deep Talent Pool '' . Jump up ^ Grobar , Matt ( December 5 , 2016 ) . `` ' Sing ' Director
Garth Jennings On Working With `` Wizards , '' The Learning Curve Of His Feature Animation Debut `` . Deadline . Retrieved December 7 , 2016 . Jump up ^ Hammond
, Pete ( August 23 , 2016 ) . `` Universal & Illumination To Launch ' Sing ' With Live Jennifer Hudson And Tori Kelly Performances At Toronto '' . Deadline .
Retrieved September 11 , 2016 . Jump up ^ McClintock , Pamela ( January 15 , 2014 ) .
</item 19>

<item 20>
Sing (2016 American film)
Contents ( hide ) 1 Plot 2 Voice cast 3 Production 4 Soundtrack 5 Release 5.1 Home media 6 Reception 6.1 Box office 6.2 Critical response 6.3 Accolades 7 Sequel
8 References 9 External links Plot ( edit ) In a world of anthropomorphic animals , koala Buster Moon owns a theater , having been interested in show business
since his father took him to his first music show as a child . Following financial problems brought up by the bank representative Judith , he tells his wealthy
friend Eddie that he will host a singing competition with a prize of $1,000 . But Buster 's assistant , Miss Crawly , accidentally appends two extra zeroes ,
and the promotional fliers showing $100,000 are blown out of Buster 's office into the city streets . Animals from all around the city gather for auditions .
Those selected include housewife and mother of 25 piglets Rosita ; street musician mouse Mike ; mobster 's son gorilla Johnny ; and punk - rock porcupine Ash .
</item 20>
=== END ITEM id=5897179c431875d5 ===

=== ITEM id=9b2888dc1e264c65 ===
Gold sentences and facts:
Sentence 0: ", "My Life As A Teenage Robot" and "The Replacements" and he also did the voice of Knotty in "" (1992) and he also did additional voices in films "Fantasia 2000" (1999) and "Sing" (2016)
  Fact 0.0: This person did voice work for My Life As A Teenage Robot.
  Fact 0.1: This person did voice work for The Replacements.
  Fact 0.2: This person did the voice of Knotty in a 1992 work whose title is blank in the sentence.
  Fact 0.3: This person did additional voices in the film Fantasia 2000 (1999).
  Fact 0.4: This person did additional voices in the film Sing (2016).
Sentence 1:  It was directed and written by Garth Jennings, co-directed by Christophe Lourdelet, and starring the voices of Matthew McConaughey, Reese Witherspoon, Seth MacFarlane, Scarlett Johansson, John C. Reilly, Taron Egerton, and Tori Kelly.
  Fact 1.0: The film was directed by Garth Jennings.
  Fact 1.1: The film was written by Garth Jennings.
  Fact 1.2: The film was co-directed by Christophe Lourdelet.
  Fact 1.3: The film starred the voices of Matthew McConaughey.
  Fact 1.4: The film starred the voices of Reese Witherspoon.
  Fact 1.5: The film starred the voices of Seth MacFarlane.
  Fact 1.6: The film starred the voices of Scarlett Johansson.
  Fact 1.7: The film starred the voices of John C. Reilly.
  Fact 1.8: The film starred the voices of Taron Egerton.
  Fact 1.9: The film starred the voices of Tori Kelly.

Retrieved items:
<item 1>
Remember the Titans
Remember the Titans is a 2000 American sports film produced by Jerry Bruckheimer and directed by Boaz Yakin.

 The screenplay, written by Gregory Allen Howard, is based on the true story of African-American coach Herman Boone, portrayed by Denzel Washington, and his
attempt to integrate the T. C. Williams High School football team in Alexandria, Virginia, in 1971.

 Will Patton portrays Bill Yoast, Boone's assistant coach.

 Real-life athletes Gerry Bertier and Julius Campbell are portrayed by Ryan Hurst and Wood Harris, respectively.
</item 1>

<item 2>
Wayne Coles-Janess
Wayne Coles-Janess is an Australian producer, writer and director of drama and documentary film and TV programs.

 Based in Melbourne, Australia, he has produced documentaries about frontier places in the country.

 He has also made some documentaries in several international locations, including during times of war.
</item 2>

<item 3>
James Dooley (composer)
James Michael "Jim" Dooley (born August 22, 1976 in New York City, New York) is an American film score composer.

 Dooley studied music at New York University, majoring in music composition.

 After finishing the university he moved to Los Angeles, where he studied music with prolific film score composers Christopher Young, Elmer Bernstein and
Leonard Rosenman.

 In 1999, he started working for Hans Zimmer as his chief technical assistant.

 He works in Santa Monica, in Hans Zimmer's film music studio Remote Control Productions (formerly "Media Ventures").

 He composed, arranged, and orchestrated music for films like "" and "The Da Vinci Code".

 He also composed music for "inFAMOUS 2", the Epic Mickey series and worked with Celldweller and Tarja Turunen.

 He released his debut album, "Veiled Nation", in 2013.
</item 3>

<item 4>
Jimmy Tatro
James Richard Tatro (born February 16, 1992) is an American actor, comedian, writer and YouTube personality.

 He is the creator and star of the YouTube channel "LifeAccordingToJimmy", which has about 2.7 million subscribers and over 440 million video views.

 Tatro writes, produces and directs each of his video sketches with his friend, Christian A. Pierce.

 Tatro has appeared in "Divergent", "Grown Ups 2", "22 Jump Street" and "", and will appear in the film "Camp Manna" alongside Gary Busey, set to be released in
2017.

 He is also starring in the true-crime satire, "American Vandal", in which he plays Dylan Maxwell, the accused vandal.

 He will also appear in the movie, Action No. 1, a film about a group of people who attempt to steal the first comic book with Superman off the actor Nicholas
Cage.
</item 4>

<item 5>
My Favorite Martian (film)
My Favorite Martian is a 1999 American science fiction comedy film starring Christopher Lloyd, Jeff Daniels, Daryl Hannah, Elizabeth Hurley, Wallace Shawn and
Ray Walston, based on the 1960s television series of the same name in which Walston starred.

 It was directed by Donald Petrie and written by Sherri Stoner and Deanna Oliver, based on the television series created by John L. Greene.

 Creatures were created by Amalgamated Dynamics from designs by Jordu Schell.

 The film grossed $36.8 million domestically against a budget of $65 million.
</item 5>

<item 6>
Winnie the Pooh (2011 film)
Winnie the Pooh is a 2011 American animated buddy musical comedy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 51st Disney animated feature film.

 Inspired by A. A. Milne's stories of the same name, the film is part of Disney's "Winnie the Pooh" franchise, the fifth theatrical "Winnie the Pooh" film
released, and Walt Disney Animation Studios' second adaptation of "Winnie-the-Pooh" stories.

 Jim Cummings reprises his vocal roles as Winnie the Pooh and Tigger, while series newcomers Travis Oates, Tom Kenny, Craig Ferguson, Bud Luckey, and Kristen
Anderson-Lopez provide the voices of Piglet, Rabbit, Owl, Eeyore, and Kanga, respectively.

 In the film, the aforementioned residents of the Hundred Acre Wood embark on a quest to save Christopher Robin from an imaginary culprit while Pooh deals with
a hunger for honey.
</item 6>

<item 7>
Are We Done Yet?
Are We Done Yet?

 is a 2007 American family comedy film starring Ice Cube.

 The film is a remake of the Cary Grant comedy "Mr. Blandings Builds His Dream House" and a sequel to the 2005 comedy "Are We There Yet?

" The film was directed by Steve Carr from a screenplay by Hank Nelken.

 It was produced by Revolution Studios and RKO Pictures and distributed by Columbia Pictures.

 The film was shot on location in Tsawwassen, British Columbia, Canada, but is set in Newberg, Oregon, United States.
</item 7>

<item 8>
Small Apartments
Small Apartments is a 2012 American comedy film directed by Jonas Åkerlund.

 It tells the story of Franklin Franklin, played by Matt Lucas, who by mistake kills his landlord, Mr. Olivetti, played by Peter Stormare.

 The cast co-stars Dolph Lundgren, Johnny Knoxville, James Caan, Billy Crystal, Juno Temple, Rebel Wilson, Saffron Burrows and Amanda Plummer.

 The screenplay was written by Chris Millis and adapted from his own novella.

 The film premiered at the South by Southwest Film Festival on March 10, 2012.
</item 8>

<item 9>
Moana (soundtrack)
Moana: Original Motion Picture Soundtrack is the soundtrack to the 2016 Disney animated film "Moana".

 The soundtrack was released by Walt Disney Records on November 19, 2016.

 It features songs written by Lin-Manuel Miranda, Mark Mancina and Opetaia Foa'i, with lyrics in English, Samoan, Tokelauan, and Tuvalu.

 The two-disc deluxe edition includes the score, which was composed by Mancina, as well as demos, outtakes and instrumental karaoke tracks.
</item 9>

<item 10>
Deep Dark Canyon
Deep Dark Canyon is a 2012 American independent dramatic thriller film by husband and wife writer/director team Abe Levy and Silver Tree.

 The film stars Ted Levine, Nick Eversman and Spencer Treat Clark.

 The film was originally called "Lawless" and was shot on location in the rural town of Guerneville, California.
</item 10>

<item 11>
Townsend Coleman
Townsend Putnam Coleman III (born May 28, 1954) is an American voice actor who performed in many animated series and TV commercials beginning in the early
1980s.

 Among his most notable roles are Michaelangelo from "Teenage Mutant Ninja Turtles", Wayne Gretzky on "ProStars" and the title character in "Where's Waldo?

" and the eponymous "The Tick" and he also did additional voices in "Dexter's Laboratory", "The Powerpuff Girls", "Adventure Time", "Animaniacs", "The Buzz on
Maggie", "Camp Lazlo", "CatDog", "Catscratch", "Danny Phantom", "Dave the Barbarian", "", "The Fairly OddParents", "Foster's Home for Imaginary Friends",
"Gravity Falls", "Hi Hi Puffy AmiYumi", "", "The Loud House", "The Mighty B!

", "My Life As A Teenage Robot" and "The Replacements" and he also did the voice of Knotty in "" (1992) and he also did additional voices in films "Fantasia
2000" (1999) and "Sing" (2016)
</item 11>

<item 12>
Winnie the Pooh (2011 film)
The film is directed by Stephen Anderson and Don Hall, adapted from Milne's books by a story team led by Burny Mattinson, produced by Peter Del Vecho, Clark
Spencer, John Lasseter, and Craig Sost, and narrated by John Cleese.
</item 12>

<item 13>
McFarland, USA
McFarland, USA (also known as McFarland) is a 2015 American sports drama film directed by Niki Caro, produced by Mark Ciardi and Gordon Gray, written by
Christopher Cleveland, Bettina Gilois and Grant Thompson with music composed by Antônio Pinto.

 The film was co-produced by Walt Disney Pictures and Mayhem Pictures.

 Based on the true story of a 1987 cross country team from a mainly Latino high school in McFarland, California, the film stars Kevin Costner as Jim White, the
school's coach, who leads the team to win a state championship.

 The film also stars Maria Bello and Morgan Saylor.
</item 13>

<item 14>
Sing (2016 American film)
Sing is a 2016 American 3D computer-animated musical comedy film produced by Illumination Entertainment.

 It was directed and written by Garth Jennings, co-directed by Christophe Lourdelet, and starring the voices of Matthew McConaughey, Reese Witherspoon, Seth
MacFarlane, Scarlett Johansson, John C. Reilly, Taron Egerton, and Tori Kelly.

 The film is about a group of anthropomorphic animals that enter a singing competition, hosted by a koala hoping to save his theater.
</item 14>

<item 15>
Fearless Frank
Fearless Frank is a 1967 film directed by Philip Kaufman.

 It is notable as the film debut of Jon Voight.

 Voight plays a murdered drifter who gets reanimated and turned into a superhero by a scientist (Severn Darden).

 Other notable cast members include "The Man With the Golden Arm" author Nelson Algren as a mobster named Needles, and "Word Jazz" vocal artist Ken Nordine as
the narrator, credited as "The Stranger."
</item 15>

<item 16>
Selma (film)
Selma is a 2014 American historical drama film directed by Ava DuVernay and written by Paul Webb.

 It is based on the 1965 Selma to Montgomery voting rights marches led by James Bevel, Hosea Williams, Martin Luther King, Jr. and John Lewis.

 The film stars actors David Oyelowo as King, Tom Wilkinson as President Lyndon B. Johnson, Tim Roth as George Wallace, Carmen Ejogo as Coretta Scott King and
Common as Bevel.
</item 16>

<item 17>
List of accolades received by Selma (film)
"Selma" is a 2014 American historical drama film directed by Ava DuVernay, and produced by Dede Gardner, Jeremy Kleiner, Christian Colson, and Oprah Winfrey.

 The screenplay was written by Paul Webb.

 The film follows the events leading up to and during the Selma to Montgomery marches, and the resulting establishment of the Voting Rights Act of 1965 which
prohibited racial discrimination in voting in the United States.

 The film stars David Oyelowo as civil rights activist Martin Luther King Jr., Tom Wilkinson as President Lyndon B. Johnson, and Tim Roth as Governor of Alabama
George Wallace.

 Carmen Ejogo, Dylan Baker, Wendell Pierce, Common, and Winfrey feature in supporting roles.
</item 17>

<item 18>
Everest (2015 film)
Everest is a 2015 British-American biographical adventure film directed and co-produced by Baltasar Kormákur, co-produced by Tim Bevan, Eric Fellner, Nicky
Kentish Barnes, Tyler Thompson and Brian Oliver and written by William Nicholson and Simon Beaufoy, adapted from Beck Weathers' memoir "Left for Dead: My
Journey Home from Everest" (2000).

 It stars an ensemble cast of Jason Clarke, Josh Brolin, John Hawkes, Robin Wright, Michael Kelly, Sam Worthington, Keira Knightley, Emily Watson, and Jake
Gyllenhaal.

 It is based on the real events of the 1996 Mount Everest disaster, and focuses on the survival attempts of two expedition groups, one led by Rob Hall (Clarke)
and the other by Scott Fischer (Gyllenhaal).
</item 18>

<item 19>
♯JusticeForFlint
Initiated by "Creed" director Ryan Coogler and "Selma" director Ava DuVernay, the free public event was held at the Whiting Auditorium in Flint, Michigan.

 Hosted by comedian Hannibal Buress, it featured singers Janelle Monáe and Ledisi, as well as actor-activists Jesse Williams and Jussie Smollett, amongst
others.

 Surprising star guest was "King of Motown" Stevie Wonder, who teamed up with Monáe for "Hell You Talkin' Bout", a protest song she had written for the people
of Flint.
</item 19>

<item 20>
A Walk in the Woods (film)
A Walk in the Woods is a 2015 American biographical comedy-drama film directed by Ken Kwapis, based on the 1998 book/memoir of the same name by Bill Bryson.

 The film stars Robert Redford, Nick Nolte and Emma Thompson.

 The film was released on September 2, 2015, by Broad Green Pictures.
</item 20>
=== END ITEM id=9b2888dc1e264c65 ===

=== ITEM id=cb5fe914ce378f37 ===
Gold sentences and facts:
Sentence 0: Originally introduced as a classical tax system , in which companies were subject to tax on their profits and companies ' shareholders were also liable to income tax on the dividends that they received , the first major amendment to corporation tax saw it move to a dividend imputation system in 1973 , under which an individual receiving a dividend became entitled to an income tax credit representing the corporation tax already paid by the company paying the dividend . The classical system was reintroduced in 1999 , with the abolition of advance corporation tax and of repayable dividend tax credits . Another change saw the single main rate of tax split into three . Tax competition between jurisdictions reduced the main corporate tax rate from 28 % in 2008 - 2010 to a flat rate of 20 % as of April 2015 .
  Fact 0.0: Corporation tax was originally introduced as a classical tax system.
  Fact 0.1: Under the classical system, companies were subject to tax on their profits.
  Fact 0.2: Under the classical system, companies' shareholders were also liable to income tax on the dividends they received.
  Fact 0.3: The first major amendment to corporation tax moved it to a dividend imputation system in 1973.
  Fact 0.4: Under the 1973 dividend imputation system, an individual receiving a dividend became entitled to an income tax credit representing the corporation tax already paid by the company paying the dividend.
  Fact 0.5: The classical system was reintroduced in 1999.
  Fact 0.6: The 1999 reintroduction of the classical system came with the abolition of advance corporation tax.
  Fact 0.7: The 1999 reintroduction of the classical system came with the abolition of repayable dividend tax credits.
  Fact 0.8: Another change saw the single main rate of tax split into three.
  Fact 0.9: Tax competition between jurisdictions reduced the main corporate tax rate from 28% in 2008-2010.
  Fact 0.10: Tax competition between jurisdictions reduced the main corporate tax rate to a flat rate of 20% as of April 2015.

Retrieved items:
<item 1>
United Kingdom corporation tax
^ Jump up to : `` Finance Act 1965 ( c. 25 ) , from UK Statute Law Database '' . UK Statutory Publications Office , Ministry of Justice . Retrieved 9 May 2007 .
Jump up ^ Tax Law Rewrite Archived 18 April 2006 at the Wayback Machine. , Her Majesty 's Revenue and Customs ( HMRC ) . Retrieved 17 April 2007 Jump up ^ ( 1 )
Income and Corporation Taxes Act 1988 ( c. 1 ) , Office of Public Sector Information , responsible for the operation of Her Majesty 's Stationery Office ( HMSO
) , ISBN 0 - 10 - 540188 - 9 Jump up ^ Most income tax rules have been rewritten in the Income Tax ( Earnings and Pensions ) Act 2003 , Income Tax ( Trading and
Other Income ) Act 2005 , and Income Tax Act 2007 . ^ Jump up to : Rates of Corporation Tax ( PDF ) Archived 9 June 2007 at the Wayback Machine. , HMRC .
</item 1>

<item 2>
United Kingdom corporation tax
United Kingdom corporation tax - wikipedia United Kingdom corporation tax Jump to : navigation , search Throughout this article , the unqualified term `` pound
'' and the £ symbol refer to the Pound sterling . UK Corporation Tax Receipts from 1999 - 2016 , both in absolute terms and as % of GDP . Taxation in the United
Kingdom UK Government Departments HM Treasury HM Revenue and Customs UK Government VAT Income tax National Insurance Corporation tax Capital gains tax Motoring
taxes Inheritance tax Stamp duty Insurance Premium Tax Air Passenger Duty PAYE Scottish Government Revenue Scotland Scottish income tax Land and Buildings
Transaction Tax Scottish Landfill Tax Air Departure Tax Welsh Government Welsh Revenue Authority Land Transaction Tax Landfill Disposals Tax Local Government
Council Tax Domestic rates in Northern Ireland Business rates in England Business rates in Wales Business rates in Scotland Business rates in Northern Ireland
In the United Kingdom , corporation tax is a corporate tax levied in the United Kingdom on the profits made by UK - resident companies and on the profits of
entities registered overseas with permanent establishments in the UK . Until 1 April 1965 , companies were taxed at the same income tax rates as individual
taxpayers , with an additional profits tax levied on companies .
</item 2>

<item 3>
United Kingdom corporation tax
This ensured that where a company paid below the small companies ' rate ( 19 % in 2004 ) , dividend payments made to non-corporates ( for example , individuals
, trusts and personal representatives of deceased persons ) would be subject to additional corporation tax , bringing the corporation tax paid up to 19 % . For
example , a company making £ 10,000 profit , and making a £ 6,000 dividend distribution to an individual and £ 4,000 to another company would pay 19 %
corporation tax on the £ 6,000 . Although this measure substantially reduced the number of small businesses incorporating , the Chancellor in the 2006 Budget
said tax avoidance by small businesses through incorporation was still a major issue , and scrapped the starting rate entirely . Historic tax revenues ( edit )
UK Corporation Tax Revenue 1999 to 2016 10,000 20,000 30,000 40,000 50,000 Taxable profits and accounting profits ( edit ) The starting point for computing
taxable profits is profits before tax ( except for a life assurance company ) .
</item 3>

<item 4>
United Kingdom corporation tax
There was a matching reduction in the basic income tax rate on dividends to 10 % , while a new higher - rate of 32.5 % was introduced which led to an overall
effective 25 % tax rate for higher rate taxpayers on dividends ( after setting this `` notional '' tax credit against the tax liability ). While non-taxpayers
were no longer able to claim this amount from the treasury ( as opposed to taxpayers who could deduct it from their tax bill ) , the 20 % ACT ( which would have
previously been deducted from the dividend before payment ) was no longer levied . The abolition of ACT was actually one of the biggest tax grabs ever by a
Chancellor , as pension companies could no longer recover the tax paid on dividends ( along with pensioners and other reliant on the income ) . This now costs
over £ 10bn a year and was one of the factors that lead to the death of the final salary pension scheme . ( ref :
http://www.telegraph.co.uk/finance/personalfinance/pensions/10798785/True-cost-of-Labours-pension-tax-raid-and-others-since-Seventies.html ) .
</item 4>

<item 5>
United Kingdom corporation tax
Nor do they apply to companies in liquidation after the first 12 months . Authorised unit trusts and open - ended investment companies are taxed at the basic
rate of income tax which is 20 % as of 2010 Life assurance companies are taxed using the above rates on shareholder profits and 20 % on policy holder profits
Companies active in the oil and gas extraction industry in the UK or on the UK Continental Shelf are subject to an additional 10 % charge on their profits from
those activities Most companies are required to pay tax nine months and a day after the end of an accounting period . Larger companies are required to pay
quarterly instalments , in the seventh , tenth , thirteenth and sixteenth months after a full accounting period starts . These times are modified where an
accounting period lasts for less than twelve months . From 2005 onwards , for tax payable on oil and gas extraction profits , the third and fourth quarterly
instalments are merged , including the supplementary 10 % charge . In the financial year 2004 -- 2005 , approximately 39,000 companies paid corporation tax at
the main rate .
</item 5>

<item 6>
United Kingdom corporation tax
`` Key economic events 1955 -- 1979 '' . biz / ed . Retrieved 17 May 2007 . `` Rates of Coorporation Tax '' ( PDF ) . HMRC . March 2007 . Archived from the
original ( PDF ) on 9 June 2007 . Retrieved 17 May 2007 . `` Metallgesellschaft Ltd and Others , Hoechst AG , Hoechst UK Ltd and Commissioners of Inland Revenue
, H.M. Attorney General ECJ Cases C - 397 / 98 and 410 / 98 ( Joined cases ) '' . European Court of Justice . 8 March 2001 . Retrieved 17 May 2007 . ``
Lankhorst - Hohorst and Finanzamt Steinfurt EJC case C - 324 / 00 '' . European Court of Justice . 12 December 2002 . Retrieved 18 May 2007 . `` Marks and
Spencer plc v David Halsey ( Her Majesty 's Inspector of Taxes ) ( 2005 ) EUECJ C - 446 / 03 '' .
</item 6>

<item 7>
United Kingdom corporation tax
In March 2001 , the government published a technical note A Review of Small Business Taxation , which considered simplification of corporation tax for small
companies through the closer alignment of their profits for tax purposes with those reported in their accounts . In July of that year , the government also
published a consultation document , Large Business Taxation : the Government 's strategy and corporate tax reforms . It set out the strategy for modernising
corporate taxes and proposals for relief for capital gains on substantial shareholdings held by companies . In August 2002 , Reform of corporation tax -- A
consultation document was published , outlining initial proposals for the abolition of the Schedular system . This was followed up in August 2003 by Corporation
tax reform -- A consultation document , which further discussed the possible abolition of the Schedular system , and also whether the capital allowances ( tax
depreciation ) system should be abolished . It also made proposals that were ultimately enacted in Finance Act 2004 . ( The first two of these listed below were
in response to threats to the UK tax base arising from recent European Court of Justice judgments . ) The changes were to : Introduction of transfer pricing
rules for UK - to - UK transactions .
</item 7>

<item 8>
United Kingdom corporation tax
The changes were to : Introduction of transfer pricing rules for UK - to - UK transactions . Transfer pricing rules require certain transactions to be deemed to
have taken place at arm 's length prices for tax purposes where they did not in fact take place as such . Merging thin capitalisation rules with the transfer
pricing rules . Thin capitalisation rules limit the amount a company can claim as a tax deduction on interest when it receives loans at non-commercial rates (
from connected parties , for example ) . Extension of the deduction for management expenses to all companies with an investment business . Previously a company
had to be wholly or mainly engaged in an investment business to qualify . In December 2004 , Corporation tax reform -- a technical note was published . It
outlined the government 's decision to abolish the schedular system , replacing the numerous schedules and cases with two pools : a trading and letting pool ;
and an `` everything else '' pool . The Government had decided that capital allowances would remain , though there would be some reforms , mostly affecting the
leasing industry .
</item 8>

<item 9>
United Kingdom corporation tax
, HMRC . Retrieved 13 April 2007 Jump up ^ `` Corporation Tax rates and reliefs - GOV.UK '' . www.gov.uk . Retrieved 2015 - 10 - 13 . ^ Jump up to :
Metallgesellschaft Ltd and Others , Hoechst AG , Hoechst UK Ltd and Commissioners of Inland Revenue , H.M. Attorney General ECJ Cases C - 397 / 98 and 410 / 98
( Joined cases ) , European Court of Justice , 2001 . Retrieved 9 May 2007 Jump up ^ `` Corporation Tax Statistics : Analyses of Corporation Tax receipts and
liabilities '' ( PDF ) . HM Revenue & Customs . 28 August 2015 . p. 8 . Archived from the original ( PDF ) on 4 March 2016 . ^ Jump up to : Corporate Tax ( PDF
) Jump up ^ Daunton , Martin ( 2002 ) . Just Taxes : The Politics of Taxation in Britain , 1914 -- 1979 ( pdf ) . Cambridge University Press .
</item 9>

<item 10>
United Kingdom corporation tax
Relief for expenses ( edit ) Most direct expenses are deductible when calculating taxable income and chargeable gains . Notable exceptions include any costs of
entertaining clients . Companies with investment business may deduct certain indirect expenses known as `` expenses of management '' when calculating their
taxable profits . A similar relief is available for expenses of a life assurance company taxed on the I minus E basis which relate to the company 's basic life
assurance and general annuity business . Donations made to charities are also normally deducted in calculating taxable income if made under Gift Aid . Rates and
payment ( edit ) The 2007 Budget announced a main rate cut from 30 % to 28 % , effective from April 2008 . At the same time , the small companies ' rate was
increased from 19 % to 20 % from April 2007 , 21 % in April 2008 , to stop `` individuals artificially incorporating as small companies to avoid paying their
due share of tax , a practice if left unaddressed would cost the rest of the taxpaying population billions of pounds '' . The rate of corporation tax is
determined by the financial year , which runs from 1 April to the following 31 March .
</item 10>

<item 11>
United Kingdom corporation tax
Under certain circumstances , UK resident companies that control a CFC pay corporation tax on what the UK tax profits of that CFC would have been . However ,
because of a wide range of exemptions , very few companies suffer a CFC charge . Schedules B , C and E used to , but no longer , exist . Authorised unit trusts
and OEICs are not liable to tax on their chargeable gains . Schedule D is itself divided into a number of cases : Scope Case I Profits from a UK trade Case III
Interest - type income and gains / losses on loans , derivatives , financial instruments and intangibles Case V Overseas income Case VI Annual income not
falling within Cases I , III and V , and other income / gains specifically taxed under Case VI Notes : Cases II and IV only apply to income tax and not
corporation tax . Strictly speaking , Corporation Tax Act 2010 replaces the historic terminology `` Schedule A '' , `` Schedule D Case I '' etc. with more
descriptive terms but this does not affect the substantive application of the schedular system so that , for example , different rules apply for utilising tax
losses depending upon the nature of the income under which the losses arises .
</item 11>

<item 12>
United Kingdom corporation tax
The 2002 Budget cut the starting rate to zero , with marginal relief applying in the same way . This caused a significant increase in the number of companies
being incorporated , as businesses that had operated as self - employed , paying income tax on profits from just over £ 5,000 , were attracted to the
corporation tax rate of 0 % on income up to £ 10,000 . Previously self - employed individuals could now distribute profits as dividend payments rather than
salaries . For companies with profits under £ 50,000 the corporation tax rate varied between 0 % and 19 % . Because dividend payments come with a basic rate tax
credit , provided the recipient did not earn more than the basic rate allowance , no further tax would be paid . The number of new companies being formed in
2002 -- 2003 reached 325,900 , an increase of 45 % on 2001 -- 2002 . The fact that individuals operating in this manner could potentially pay no tax at all was
felt by the government to be unfair tax avoidance , and the 2004 Budget introduced a Non-Corporate Distribution Rate .
</item 12>

<item 13>
United Kingdom corporation tax
Financial year FY17 started on 1 April 2017 and ends on 31 March 2018 . Where a company 's accounting period straddles a financial year in which the corporation
tax rate has changed , the company 's profits for that period are split . For example , a company paying small companies ' rate with its accounting period
running from 1 January to 31 December , and making £ 100,000 of profit in 2007 , would be deemed to have made 90 / 365 * £ 100,000 = £ 24,657.53 in FY06 ( there
are 90 days between 1 January and 31 March ) , and 275 / 365 * £ 100,000 = £ 75 , 34.47 in FY07 , and would pay 19 % on the FY06 portion , and 20 % on the FY07
portion . From 1 April 2010 HM Revenue & Customs updated their terminology and the former Small Companies ' Rate is now called Small Profits Rate .
</item 13>

<item 14>
United Kingdom corporation tax
These 4.7 % of active companies are responsible for 75 % of all corporation tax receipts . Around 224,000 companies paid the small companies rate , with 34,000
benefiting from marginal relief . 264,000 were in the starting rate , with 269,000 benefiting from the lower band of marginal relief . The total revenue was £
41.9 bn from 831,885 companies . Only 23480 companies had a liability in excess of £ 100,000 . HM Revenue and Customs powers of enquiry ( edit ) HMRC has one
year from the normal filing date , which is itself one year after the end of the period of account , to open an enquiry into the return . This period is
extended if the return is filed late . The enquiry continues until all issues that HMRC wish to enquire about a return are dealt with . However , a company can
appeal to the Commissioners of Income Tax to close an enquiry if they feel there is undue delay . If either side disputes the amount of tax that is payable ,
they may appeal to either the General or Special Commissioners of Income Tax .
</item 14>

<item 15>
United Kingdom corporation tax
Finance Act 1965 replaced this structure for companies and associations with a single corporate tax , which took its basic structure and rules from the income
tax system . Since 1997 , the UK 's Tax Law Rewrite Project has been modernising the UK 's tax legislation , starting with income tax , while the legislation
imposing corporation tax has itself been amended , the rules governing income tax and corporation tax have thus diverged . Corporation tax was governed by the
Income and Corporation Taxes Act 1988 ( as amended ) prior to the rewrite project . Originally introduced as a classical tax system , in which companies were
subject to tax on their profits and companies ' shareholders were also liable to income tax on the dividends that they received , the first major amendment to
corporation tax saw it move to a dividend imputation system in 1973 , under which an individual receiving a dividend became entitled to an income tax credit
representing the corporation tax already paid by the company paying the dividend . The classical system was reintroduced in 1999 , with the abolition of advance
corporation tax and of repayable dividend tax credits . Another change saw the single main rate of tax split into three .
</item 15>

<item 16>
United Kingdom corporation tax
Corporate Tax rates for Financial Years 2008 -- 2014 2008 -- 2010 2011 2012 2013 2014 Small profits rate 21 % 20 % 20 % 20 % 20 % Small profits upper limit £
300,000 £ 300,000 £ 300,000 £ 300,000 £ 300,000 Marginal relief limits £ 300,001 -- £ 1,500,000 £ 300,001 -- £ 1,500,000 £ 300,001 -- £ 1,500,000 £ 300,001 -- £
1,500,000 £ 300,001 -- £ 1,500,000 Main rate 28 % 26 % 24 % 23 % 21 % Notes : The bands shown on the right hand side are divided by one plus the number of
associates ( usually the only associates a company has are fellow group companies , but the term is more widely defined ) The reduced rates do not apply to
close investment holding companies ( companies controlled by fewer than 5 people ( plus associates ) or by their directors / managers , whose main activity is
the holding of investments ) .
</item 16>

<item 17>
United Kingdom corporation tax
Another change saw the single main rate of tax split into three . Tax competition between jurisdictions reduced the main corporate tax rate from 28 % in 2008 -
2010 to a flat rate of 20 % as of April 2015 . The UK government faced problems with its corporate tax structure , including European Court of Justice
judgements that aspects of it are incompatible with EU treaties . Tax avoidance schemes marketed by the financial sector have also proven an irritant , and been
countered by complicated anti-avoidance legislation . The complexity of the corporation tax system is a recognised issue . The Labour government , supported by
the Opposition parties , carried through wide - scale reform from the Tax Law Rewrite project , resulting in the Corporation Tax Act 2010 . The tax has slowly
been integrating generally accepted accounting practice , with the corporation tax system in various specific areas based directly on the accounting treatment .
Total net corporation tax receipts in 2014 - 15 were £ 43.0 billion , which was an increase of 7 % from £ 40.3 billion in 2013 - 14 .
</item 17>

<item 18>
United Kingdom corporation tax
The 1979 Conservative Budget of Geoffrey Howe cut the small companies ' rate to 40 % , followed by a further cut in the 1982 Budget to 38 % . The Budgets of
1983 -- 1988 saw sharp cuts in both main and small companies ' rates , falling to 35 % and 25 % respectively . Budgets between 1988 and 2001 brought further
falls to a 30 % main rate and 19 % small companies ' rates . From April 1983 to March 1997 the small companies ' rate was pegged to the basic rate of income tax
. During the 1980s there was briefly a higher rate of tax imposed for capital profits . Chancellor Gordon Brown 's 1999 Budget introduced a 10 % starting rate
for profits from £ 0 to £ 10,000 , effective from April 2000 . Marginal relief applied meaning companies with profits of between £ 10,000 and £ 50,000 paid a
rate between the starting rate and the small companies ' rate ( 19 % in 2000 ) .
</item 18>

<item 19>
United Kingdom corporation tax
The tax is charged in respect of the company 's accounting period , which is normally the 12 - month period for which the company prepares its accounts .
Corporation tax is administered by Her Majesty 's Revenue and Customs ( HMRC ) . Assessment ( edit ) Corporation tax is levied on the net profits of a company .
Except for certain life assurance companies , it is borne by the company as a direct tax . Up until 1999 no corporation tax was due unless HMRC raised an
assessment on a company . Companies were , however , obliged to report certain details to HMRC so that the right amount could be assessed . This changed for
accounting periods ending on or after 1 July 1999 , when self - assessment was introduced . Self - assessment means that companies are required to assess
themselves and take full responsibility for that assessment . If the self - assessment is wrong through negligence or recklessness , the company can be liable
to penalties . The self - assessment tax return needs to be delivered to HMRC 12 months after the end of the period of account in which the accounting period
falls ( although the tax must be paid before this date ) .
</item 19>

<item 20>
United Kingdom corporation tax
It is one of the biggest tax grabs ever , sold as ' the abolition of a tax ' . ACT that had been incurred prior to 1999 could still be set off against a company
's tax liability , provided it would have been able to set it off under the old imputation system . In order to keep the stream of payments associated with
advance corporation tax payment , ' large ' companies ( comprising the majority of corporation tax receipts ) were subjected to a quarterly instalments scheme
for tax payment . Rates ( edit ) On its introduction in 1965 , corporation tax was charged at 40 % , rising to 45 % in the 1969 Budget . The rate then fell to
42.5 % in the second Budget of 1970 and 40 % in 1971 . In 1973 , alongside the introduction of advance corporation tax ( ACT ) , Conservative chancellor Anthony
Barber created a main rate of 52 % , together with a smaller companies ' rate of 42 % . This apparent increase was negated by the fact that under the ACT scheme
, dividends were no longer subject to income tax .
</item 20>
=== END ITEM id=cb5fe914ce378f37 ===
