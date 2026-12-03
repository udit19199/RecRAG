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

=== ITEM id=bbd2eccceca402f9 ===
Gold sentences and facts:
Sentence 0: Dian Bachar (; born October 26, 1970 in Denver, Colorado) is an American actor most notable for his roles in various films by or starring his friends Trey Parker and Matt Stone, such as "Cannibal! The Musical" (George Noon), "Orgazmo" (Ben Chapleski) and his most famous role as Kenny "Squeak" Scolari in 1998's "BASEketball", as well as making the occasional appearance on "South Park". He appeared as an alien engineer in "Galaxy Quest". Although the bulk of his scenes were cut, he can be seen on the DVD's "Special Features".
  Fact 0.0: Dian Bachar was born on October 26, 1970 in Denver, Colorado.
  Fact 0.1: Dian Bachar is an American actor.
  Fact 0.2: Dian Bachar is most notable for his roles in various films by or starring his friends Trey Parker and Matt Stone.
  Fact 0.3: Dian Bachar played George Noon in 'Cannibal! The Musical'.
  Fact 0.4: Dian Bachar played Ben Chapleski in 'Orgazmo'.
  Fact 0.5: Dian Bachar's most famous role was Kenny 'Squeak' Scolari in 1998's 'BASEketball'.
  Fact 0.6: Dian Bachar makes the occasional appearance on 'South Park'.
  Fact 0.7: Dian Bachar appeared as an alien engineer in 'Galaxy Quest'.
  Fact 0.8: Although the bulk of Dian Bachar's scenes in 'Galaxy Quest' were cut, he can be seen on the DVD's 'Special Features'.
Sentence 1: Trey Parker voices four of the main characters: Stan Marsh, Eric Cartman, Randy Marsh and Mr. Garrison. He also provides the voices of several recurring characters, such as Clyde Donovan, Mr. Hankey, Mr. Mackey, Stephen Stotch, Jimmy Valmer, Timmy Burch, Tuong Lu Kim and Phillip.
  Fact 1.0: Trey Parker voices four of the main characters on 'South Park': Stan Marsh, Eric Cartman, Randy Marsh and Mr. Garrison.
  Fact 1.1: Trey Parker also provides the voices of several recurring characters, such as Clyde Donovan, Mr. Hankey, Mr. Mackey, Stephen Stotch, Jimmy Valmer, Timmy Burch, Tuong Lu Kim and Phillip.
Sentence 2: "Insecurity" is the tenth episode of the sixteenth season of the American animated sitcom "South Park", and the 233rd episode of the series overall. It aired on Comedy Central in the United States on October 10, 2012.
  Fact 2.0: 'Insecurity' is the tenth episode of the sixteenth season of the American animated sitcom 'South Park'.
  Fact 2.1: 'Insecurity' is the 233rd episode of 'South Park' overall.
  Fact 2.2: 'Insecurity' aired on Comedy Central in the United States on October 10, 2012.

Retrieved items:
<item 1>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Antonio Banderas as Burger Beard, the pirate who stole the Krabby Patty formula Matt Berry as the voice of Bubbles, a time - traveling dolphin
Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as the voice of Perch Perkins and other fish characters Nolan North as the voice of
Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 1>

<item 2>
List of The Cleveland Show characters
Cleveland Brown (voiced by Mike Henry) is the protagonist of the series. He is a heavy - set African - American male who is very polite to everyone and has a
unique laugh. He was formerly one of Peter Griffin's best friends in Family Guy and also owned and ran a deli. In ``Pilot ''he moves to the town of Stoolbend,
Virginia to show his son where he grew up (even though Cleveland was in love with Donna but they were only friends and she did not know it). Eventually
re-sparking his relationship with her, they get married and he and his son move in with her and her two children. Cleveland is usually depicted as exceedingly
gentle and patient, and it is only on rare occasions that he has been known to lose his temper and resort to violence. However, Cleveland gets visibly annoyed
with racist behavior, which sometimes is justified. He often acts as the voice of caution when other characters hatch harebrained schemes. Cleveland's speech is
slow and almost elongated in Family Guy, but in The Cleveland Show his voice has a wide variety. Various flashbacks give conflicting histories of his speech
patterns.
</item 2>

<item 3>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 3>

<item 4>
Linda Cardellini
Linda Edna Cardellini / kɑːrdɛlɪni / kar - DEL - i - NEE (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and
Geeks, Samantha Taggart on ER, Velma Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series
Mad Men, Meg Rayburn on the Netflix original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for
voicing roles in animated projects such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity
Falls, and Megan in Sanjay and Craig.
</item 4>

<item 5>
Linda Cardellini
Linda Edna Cardellini (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and Geeks, Samantha Taggart on ER, Velma
Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series Mad Men, Meg Rayburn on the Netflix
original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for voicing roles in animated projects
such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity Falls, and Megan in Sanjay and
Craig.
</item 5>

<item 6>
Steven Zirnkilton
Steven M. Zirnkilton (born Stephen Morgan Zirnkilton; August 18, 1958) is an American voice - over actor and former politician from Maine. Zirnkilton is known
for providing the opening narration of all US shows in the Law & Order franchise. He received the job after he was originally hired by series creator Dick Wolf
for a small part on Law & Order.
</item 6>

<item 7>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 7>

<item 8>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 8>

<item 9>
The Boss Baby
The Boss Baby is a 2017 American computer - animated comedy film loosely based on the 2010 picture book of the same name by Marla Frazee and produced by
DreamWorks Animation. Directed by Tom McGrath and written by Michael McCullers, the film stars the voices of Alec Baldwin as the title character, along with
Miles Bakshi, Steve Buscemi, Jimmy Kimmel, Lisa Kudrow, and Tobey Maguire. The plot follows a baby who is a secret agent in the war for adults' love between
babies and puppies.
</item 9>

<item 10>
Lori Alan
Lori Alan is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated television series SpongeBob
SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear video game series. Alan is
active with animal rescue and politics, and she currently lives in Los Angeles.
</item 10>

<item 11>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 11>

<item 12>
Lori Alan
Lori Alan (born July 18, 1966) is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated
television series SpongeBob SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear
video game series. Alan is active with animal rescue and politics, and she currently lives in Los Angeles.
</item 12>

<item 13>
List of American Dad! characters
Barry Robinson (voiced by Eddie Kaye Thomas for the normal voice, Craig Ferguson for the evil voice) -- Steve's morbidly obese friend, who has an inarticulate,
strident, and sloppy vocal quality. Stan disdains Barry, often impulsively yelling insults at him about his weight without even knowing why. Like Snot, Barry
can speak Klingon and seems to be able to read Quenya. Barry apparently has a fetish for Miss Piggy. His borderline mentally retarded and innocent personality
is the result of powerful anti-psychotic pills. In ``one episode ''after stopping his medication regimen, Barry turns into a deranged and demonic mastermind,
speaking in a low - pitched voice`` like Gary Oldman'', framing Steve for the destruction of Stan's beloved commemorative plates. Barry did this in an attempt
to replace Steve within his immediate family. Barry's madness grows worse over the episode, culminating with him trying to eliminate everyone that might get
between himself and Stan. Steve ultimately tricks Barry into taking his medication, reverting him back to his usual self.
</item 13>

<item 14>
Take Your Daughter to Work Day (The Office)
Stanley angrily reprimands a confused Ryan for his ``motives '', which Ryan later described as`` one of the most frightening experiences'' of his life.
</item 14>

<item 15>
Hank Voight
In ``Start Digging '', Hank is offered a meritorious promotion to Lieutenant by Commander Emma Crowley (Barbara Eve Harris) and the CPD brass as part of the new
Chicago Police Superintendent's reorganization of the department that includes getting officers like him off the streets. However, before Hank could either
accept or decline the promotion, his son Justin was assaulted and later died of his injuries, causing Hank to go on a revenge mission using whatever means
necessary to find Justin's murderer. He takes the murderer to the silos, he makes him dig a hole and then kills him.
</item 15>

<item 16>
Dog with a Blog
Stan panicked and shouted Robert's name right in front of her, exposing his secret and making Grandma James faint. Stan is also very sensitive about being
called ``just a dog '', which Avery called him in the episode`` Stan Runs Away''. After a year of secretly writing a blog about his experiences with the family,
Avery, Chloe, and Tyler soon discover Stan's blog in ``The Kids Find Out Stan Blogs ''.
</item 16>

<item 17>
Insecurity (South Park)
"Insecurity" is the tenth episode of the sixteenth season of the American animated sitcom "South Park", and the 233rd episode of the series overall. It aired on
Comedy Central in the United States on October 10, 2012.
</item 17>

<item 18>
Colleen Ballinger
Ballinger then purchased a new home in Encino, California. Ballinger met actor Erik Stocklin in 2016 when she cast him to play Miranda's love interest in Haters
Back Off. The couple began dating by early 2018 and confirmed the relationship publicly in June 2018. Later the same month, Ballinger announced that she and
Stocklin are engaged and expecting their first child.
</item 18>

<item 19>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' animated feature film The Lion King (1994) as the main antagonist. The character is voiced by
Jeremy Irons while his singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his
singing voice. Subsequently, Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in which he is voiced
entirely by Cummings, and has a non speaking role in The Lion King 11⁄2 as well as appearing in the Broadway musical adaptation of the film, in which the role
of Scar was originated by John Vickery.
</item 19>

<item 20>
A Series of Unfortunate Events (TV series)
Presley Smith as Sunny Baudelaire, the infant child of the Baudelaires with unnaturally strong teeth. Tara Strong provides Sunny's babbling sound effects, the
meaning of which is often translated in subtitles.
</item 20>

<item 21>
John Kassir
He is also known for his various roles in season 1 of The Amanda Show. He voiced the Ice King in the original Adventure Time pilot but was replaced by Tom Kenny
for the series. He also provided additional voice over work for Sonic the Hedgehog, Eek! The Cat, The Brothers Flub, Dead Rising, Casper's Scare School, Spider
- Man 3, Curious George 2: Follow That Monkey!, Diablo III, Monsters University, The Prophet, Halo 5: Guardians and The Secret Life of Pets.
</item 21>

<item 22>
List of Family Guy cast members
Lacey Chabert voiced Meg for the first production season (14 episodes), but, because of a contractual agreement, was never credited. Chabert left the series due
to time constraints with her acting role in Party of Five, as well as schoolwork. Norm Macdonald voiced the character of Death in a second season episode of
Family Guy. He was subsequently replaced by Adam Carolla in all other appearances. Jon Cryer originally voiced Kevin Swanson in his first appearance, before the
role was passed temporarily onto Seth MacFarlane. The character was written out of the series for several years, with Scott Grimes taking over the voice when
the character returned. Fairuza Balk was the original voice of high school bully Connie D'Amico until Lisa Wilhoit took over the character in the third season.
</item 22>

<item 23>
It's Garry Shandling's Show
The series' theme song was ``This is the Theme to Garry's Show '', sung by Los Angeles musician Bill Lynch. The song's lyrics are self - referential, explaining
how the song came to be (`` Garry called me up and asked if I would write his theme song'') and asking what the listener thinks of it.
</item 23>

<item 24>
Big Mouth (TV series)
Nick Kroll as: Nick Birch, an adolescent boy, with a mother named Diane who babies him and father named Elliot who overshares. He also has an older brother
named Judd and a sister named Leah. Maurice the Hormone Monster, a wild thing - type monster who follows Andrew around and is responsible for his brooding
sexual desires, which frequently occur at inappropriate moments. Coach Steve, the middle school gym class teacher, who is incompetent and overly talkative,
often trying to get his colleagues -- or even the students -- to hang out (often to no avail). It is heavily implied that the coach may be mentally disabled.
Kroll also voices Lola, Lady Liberty, a ladybug, Joe Walsh, the ghosts of Picasso and Richard Burton, and Sylvester Stallone.
</item 24>

<item 25>
A Piñata Named Desire
"A Piñata Named Desire" is the eleventh episode of the sixth season of the animated comedy series "American Dad!". It first aired on Fox in the United States on
February 13, 2011. This episode mainly centers on Roger and Stan, who begin to experience tensions growing against each other for the dominant figure in the
house. Roger becomes tired of Stan's stance as the authoritarian figure of the house, and he challenges Stan's leadership qualities. Stan insists that he is
better at Roger at everything, and he tells him that he has a mission that involves acting. Unknown to Stan, Roger spies on him, only to find out that Stan is a
terrible actor. Roger later boasts to the house that he is a better actor than Stan, but he eventually teaches him to improve his acting skills. Meanwhile,
Steve and his friends plan to throw their last slumber party together.
</item 25>

<item 26>
Cleveland Brown
In the earlier seasons of Family Guy, Cleveland frequently appeared alongside his wife Loretta Brown (voiced by Alex Borstein), until their divorce was
portrayed in the Family Guy season 4 episode ``The Cleveland -- Loretta Quagmire ''. The pilot episode of The Cleveland Show depicts Cleveland's farewell to the
familiar characters and settings of Family Guy. The Cleveland Show establishes its setting of Stoolbend, Virginia as Cleveland's childhood home town, and
introduces a new family and set of characters supporting Cleveland as lead. Following The Cleveland Show's cancellation in 2013, Cleveland returned to Family
Guy.
</item 26>

<item 27>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Matt Berry as the voice of Bubbles, a time - traveling dolphin Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as
the voice of Perch Perkins and other fish characters Nolan North as the voice of Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as
the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 27>

<item 28>
List of South Park cast members
Trey Parker voices four of the main characters: Stan Marsh, Eric Cartman, Randy Marsh and Mr. Garrison. He also provides the voices of several recurring
characters, such as Clyde Donovan, Mr. Hankey, Mr. Mackey, Stephen Stotch, Jimmy Valmer, Timmy Burch, Tuong Lu Kim and Phillip.
</item 28>

<item 29>
List of Family Guy cast members
The recurring guest voices include Adam Carolla as Death, Patrick Stewart as Susie Swanson, Scott Grimes as Kevin Swanson and Sanaa Lathan as Donna Tubbs Brown.
Previous recurring guests included Phyllis Diller in three episodes as Peter's Mother, Thelma, and Charles Durning as Peter's father, Francis. Both characters
have since died, but Durning returned once to play Francis as a ghost. Early in the show's run, Fred Willard and Jane Lynch had a recurring role as a family of
nudists. James Woods as James Woods.
</item 29>

<item 30>
Stephen Russell
Stephen Russell is an American actor, writer, theater director, and voice actor best known for his voice acting in the "Thief" video game series as the
protagonist Garrett and the Mister Handys in the "Fallout" series.
</item 30>

<item 31>
The Boss Baby
The Boss Baby is a 2017 American computer - animated adventure comedy film loosely based on the 2010 picture book of the same name written and illustrated by
Marla Frazee and produced by DreamWorks Animation. It was directed by Tom McGrath and written by Michael McCullers, and stars the voices of Alec Baldwin as the
title character, along with Miles Bakshi, Steve Buscemi, Jimmy Kimmel, Lisa Kudrow, and Tobey Maguire. The plot follows a baby who is a secret agent in the war
between babies and puppies.
</item 31>

<item 32>
List of Family Guy cast members
Alex Borstein voices Lois Griffin, Asian correspondent Tricia Takanawa, Loretta Brown and Lois' mother Barbara Pewterschmidt. Borstein was asked to provide a
voice for the pilot while she was working on MADtv. She had not met MacFarlane or seen any of his artwork and said it was ``really sight unseen ''. At the time,
Borstein performed in a stage show in Los Angeles, in which she played a redhead mother whose voice she had based on one of her cousins. The voice was
originally slower (and deeper for the original series), but when MacFarlane heard it, he replied`` Make it a little less fucking annoying... and speed it up, or
every episode will last four hours.''
</item 32>

<item 33>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' 32nd animated feature film The Lion King (1994). The character is voiced by Jeremy Irons
while his singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his singing voice.
Subsequently, Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in both of which he is voiced entirely by
Cummings, as well as appearing in the Broadway musical adaptation of the film, in which the role of Scar was originated by John Vickery.
</item 33>

<item 34>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 34>

<item 35>
Junior Stanislas
He started his career in the youth team of West Ham United at the age of 10 in 2000. He signed a three-year academy contract in the summer of 2006, playing
regularly for the under-18 side and reserves. In November 2008, he joined League One club Southend United on a six-week loan. He made his first-team debut for
West Ham in March 2009, at the age of 19. He signed a three-and-a-half-year contract in April 2009.
</item 35>

<item 36>
Zach McGowan
Zachary Brendan McGowan (born May 5, 1980) is an American film and television actor and voice - over artist. He is known for his roles in television series
Shameless as Jody, Agents of S.H.I.E.L.D. as Anton Ivanov / The Superior, Black Sails as Charles Vane, and The 100 as Roan. Other highlights include parts in
the films Terminator Salvation, The Hunt for Eagle One, and the sequel The Hunt for Eagle One: Crash Point. He guest - starred in the television series Numbers,
CSI: Miami, and Cold Case, with voice - over work for the Scream Awards, Animal Planet and the video games Tom Clancy's Ghost Recon: Future Soldier, Resident
Evil: Operation Raccoon City, and Iron Man.
</item 36>

<item 37>
Daniel Stern (actor)
Daniel Jacob Stern (born August 28, 1957) is an American film and television actor, director and screenwriter. He is known for his roles as Marv Merchants in
Home Alone, Home Alone 2: Lost in New York, and the voice of Adult Kevin Arnold on the television series The Wonder Years. He also starred in the horror comedy
film Otis.
</item 37>

<item 38>
Andy Serkis
In 2015, Serkis began playing Ulysses Klaue in the Marvel Cinematic Universe, beginning with Avengers: Age of Ultron, which will be followed by Black Panther
(2018). Serkis has his own production company and motion capture workshop, The Imaginarium Studios in London, which he used for Jungle Book. He made his
directorial debut with Imaginarium's 2017 film Breathe.
</item 38>

<item 39>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is known for voicing the role of Lois Griffin on the
animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 39>

<item 40>
Joey Johnson (Days of Our Lives)
Joey Johnson is a fictional character from Days of Our Lives, an American soap opera on the NBC network, currently portrayed by James Lastovic. Introduced in
2008, Joey was created by head writers Dena Higley and Victor Gialanella as the youngest child of supercouple, Steve ``Patch ''Johnson and Kayla Brady (Stephen
Nichols and Mary Beth Evans). The role was originated by siblings Brody and Jonas -- who vacated the role in 2009 when the character was written out. Child
actor, Jadon Wells appeared in the role of Joey on a recurring basis from 2012 to 2014. In 2015, the character was rapidly aged to 16 when Lastovic stepped into
the role. Joey returns having skipped out on boarding school suffering from abandonment issues. It is later revealed that Joey has secretly been conspiring with
Ava Vitali (Tamara Braun) to orchestrate Patch and Kayla's reunion. Unbeknownst to Joey, Ava is his father's ex-lover and has caused quite a bit of trouble for
Kayla and the rest of the Brady family.
</item 40>

<item 41>
Rapture's Delight
"Rapture's Delight" is the ninth episode of the sixth season of the American animated television series "American Dad!". It originally aired on Fox in the
United States on December 13, 2009. This episode centers around Stan and Francine's life after the vast majority of the church, including Hayley and Steve, are
raptured. When Stan begins to blame Francine for not getting into heaven, Francine ends their relationship and befriends a man whom she later finds out to be
Jesus. Francine becomes his bride, leaving Stan behind to participate in the armageddon.
</item 41>

<item 42>
Neil Patrick Harris
Neil Patrick Harris (born June 15, 1973) is an American actor, comedian, magician, and singer, known primarily for his comedy roles on television and his
dramatic and musical stage roles. On television, he is known for playing the title character on Doogie Howser, M.D. (1989 -- 1993), Barney Stinson on How I Met
Your Mother (2005 -- 2014, for which he was nominated for four Emmy Awards), and Count Olaf on A Series of Unfortunate Events (2017 onward).
</item 42>

<item 43>
Bill Fagerbakke
William Mark Fagerbakke (/ ˈfeɪɡərbɑːki /; born October 4, 1957) is an American actor and voice actor. He is best known for his long - running roles as Patrick
Star in the animated series SpongeBob SquarePants and Michael ``Dauber ''Dybinski on the sitcom Coach. He also appeared in 12 episodes of the sitcom How I Met
Your Mother as Marshall Eriksen's father Marvin.
</item 43>

<item 44>
Freddie Stroma
Frederic Wilhelm C.J. Sjöström (born 8 January 1987), known professionally as Freddie Stroma, is a British actor and model, best known for playing Cormac
McLaggen in the Harry Potter film series and Luke in the 2011 musical comedy film A Cinderella Story: Once Upon a Song. He starred as Adam Cromwell on the
dramedy series Unreal, which premiered on Lifetime in June 2015. He starred as Brit Vayner in the 2016 Michael Bay war film, 13 Hours: The Secret Soldiers of
Benghazi. In 2016, he played H.G. Wells in the ABC series, Time After Time.
</item 44>

<item 45>
Pamela Adlon
Pamela Fionna Adlon (née Segall; born July 9, 1966) is an American actress, voice actress, screenwriter, producer, and director. Adlon voiced Bobby Hill on King
of the Hill, for which she won an Emmy Award, and the title character from the Pajama Sam video games. She is also known for playing Dolores in Grease 2 and
Ashley Spinelli on the animated series Recess, and for her appearances on Californication and Louie, on which she is also a consulting producer. Adlon currently
stars in and writes the FX comedy television series Better Things, which has won a Peabody Award, which she co-created with Louis C.K.
</item 45>

<item 46>
This Is Us
Most episodes feature a storyline taking place in the present (2016 -- 2018, contemporaneous with airing) and a storyline taking place at a set time in the
past; but some episodes are set in one time period or use multiple flashback time periods. Flashbacks often focus on Jack and Rebecca c. 1980 both before and
after their babies' birth, or on the family when the Big Three are children (at least ages 8 -- 10) or adolescents; these scenes usually take place in
Pittsburgh, where the Big Three are born and raised. Various other time periods and locations have also served as settings. Recently, the show has flashed back
to follow the lives of newer characters, such as Randall's foster child, Deja. As adults, Kate lives in Los Angeles, Randall and his family are in New Jersey,
and Kevin relocates from Los Angeles to New York City.
</item 46>

<item 47>
Liam Garrigan
Liam Thomas Garrigan (born 17 October 1981) is an English theatre and television actor. As a youth he attended classes at Kingston upon Hull's Northern Stage
Company and was a student at Wyke College, Kingston upon Hull. His first television role was as Nic Yorke in the BBC continuing drama series Holby City. He is
best known for his roles as Ian Al - Harazi on the Fox series 24: Live Another Day and King Arthur in the ABC series Once Upon a Time and Transformers: The Last
Knight.
</item 47>

<item 48>
The Cleveland Show
Reagan Gomez - Preston plays Roberta Tubbs, the stepdaughter of Cleveland. Gomez has stated that she uses her own voice to portray Roberta, and that she herself
gets mistaken for a fifteen - year - old over the phone ``all the time. ''Before Gomez was cast as Roberta, Nia Long (who co-starred with Lathan in The Best Man
franchise) provided the character's voice during the first thirteen episodes. According to Long, she was replaced because producers decided they wanted an
actress with a younger - sounding voice, given that the character is a teenager.
</item 48>

<item 49>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 49>

<item 50>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 50>

<item 51>
List of American Dad! characters
Steve ultimately tricks Barry into taking his medication, reverting him back to his usual self. This facet of his personality is hinted at when he helps Snot
and Toshi beat up a drugged Steve and screams that they should kill Steve's whole family. Barry describes his parents as ignorant and implies that they engage
in bondage sex play and smoke pot. Other statements about his parents imply that they abuse him or are negligent, making him sleep in their basement and often
forgetting he is their son (and that they even have a son).
</item 51>

<item 52>
The Loud House
Lynn Loud, Sr. (voiced by Brian Stepanek) -- He is the father of the Loud children. His whole face is unseen until ``11 Louds a Leapin '. ''Lynn Sr. often
breaks up fights between his children before it goes too far. In addition, Lynn Sr. does all the cooking in the family as he dreams of being a chef and open his
own restaurant someday. In`` Along Came a Sister'', it is revealed that he has a fear of spiders like Leni. In ``Anti-Social, ''it is revealed that he has a
band called the Clang with Kotaro.
</item 52>

<item 53>
Dian Bachar
Dian Bachar (; born October 26, 1970 in Denver, Colorado) is an American actor most notable for his roles in various films by or starring his friends Trey
Parker and Matt Stone, such as "Cannibal! The Musical" (George Noon), "Orgazmo" (Ben Chapleski) and his most famous role as Kenny "Squeak" Scolari in 1998's
"BASEketball", as well as making the occasional appearance on "South Park". He appeared as an alien engineer in "Galaxy Quest". Although the bulk of his scenes
were cut, he can be seen on the DVD's "Special Features".
</item 53>

<item 54>
Ethan Cutkosky
Ethan Francis Cutkosky (born August 19, 1999) is an American actor, best known for his roles as Barto in The Unborn and as Carl Gallagher on the Showtime series
Shameless.
</item 54>

<item 55>
Thurl Ravenscroft
Thurl Arthur Ravenscroft (/ ˈθɜːrl ˈreɪvənzkrɒft /; February 6, 1914 -- May 22, 2005) was an American voice actor and bass singer known as the booming voice
behind Tony the Tiger in Kellogg's Frosted Flakes for more than five decades. He was also the uncredited vocalist for the song ``You're a Mean One, Mr. Grinch
''from the classic Christmas television special, Dr. Seuss' How the Grinch Stole Christmas!
</item 55>

<item 56>
Meg Griffin
Meg made her first appearance on television when Family Guy debuted on Fox on January 31, 1999, with the episode ``Death Has a Shadow ''. Originally voiced by
Lacey Chabert during the first season, she has been voiced by Mila Kunis since season 2, although Chabert returned to voice Meg in Yug Ylimaf and Back to the
Pilot.
</item 56>

<item 57>
Rachael MacFarlane
Rachael Ann MacFarlane Laudiero (born March 21, 1976) is an American voice actress and singer best known as the voice of character Hayley Smith on the animated
television show American Dad!, which was co-created by her older brother Seth MacFarlane. She also voiced Supreme Leader Numbuh 362 in Codename: Kids Next Door
and Kate Lockwell in Starcraft II.
</item 57>

<item 58>
Jamieson Price
Jamieson Kent Price (born April 28, 1961) is an American voice actor, best known for his deep and booming voice for numerous anime and video games. He is known
as the voice of Largo the Black Lion in "Tales of the Abyss", Iron Tager from the "BlazBlue" series, the Count of Monte Cristo in "Gankutsuou", Ovan in
".hack//G.U.", and Galbalan, the main villain of "" and Milton Grimm from "Ever After High". Price also had a part in the 2000 movie "The Patriot".
</item 58>

<item 59>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is best known for voicing the role of Lois Griffin on
the animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 59>

<item 60>
13 Hours: The Secret Soldiers of Benghazi
On January 14, 2015, John Krasinski was cast in the film, to play one of the lead roles, a former US Navy SEAL. On February 3, Pablo Schreiber also signed on to
star in the film, playing Kris "Tanto" Paronto, one of the six-man security team. On February 6, James Badge Dale was set to star, as the leader of the security
team. Max Martini was cast as another member of the security team on February 17, 2015. David Denman signed on to star in the film on March 3, 2015, playing
Boon, an elite sniper. On March 5, 2015, THR reported that Dominic Fumusa also signed on, to play John "Tig" Tiegen, one of the members of the security team,
who is also a former Marine with weapons expertise. Freddie Stroma was added to the cast on March 17, 2015 to play the role of an undercover CIA officer in
Libya. On May 7, 2015, Toby Stephens was set to play Glen "Bub" Doherty, another of the security team members.
</item 60>

<item 61>
Steve Smith (American Dad!)
Steven Anita ``Steve ''Smith is a fictional character in the animated television series American Dad!, voiced by Scott Grimes. He is Stan and Francine Smith's
only son and Hayley's younger brother as well as the youngest of the series' six main characters.
</item 61>

<item 62>
List of The Cleveland Show characters
Various flashbacks give conflicting histories of his speech patterns. He is shown as a more sexual, stupid, and violent character in his new form than he was
originally.
</item 62>

<item 63>
Dog with a Blog
The Voice of ``Stan ''(Stephen Full) is the James - Jennings family's new dog who blogs and talks. He keeps his secret of talking from Ellen and Bennett, and
the only people who know that Stan can talk are Avery, Tyler, Chloe, Karl, and Grandma James. Stan hates noisy pomeranians and has a deep love of poodles. It is
shown that Avery is his favorite child which is also based on the fact they talk to each other the most of the three kids. As shown in`` World of Woofcraft'',
he likes the game ``Realm of the Tower ''. Although at times he seems almost human, he is still a dog and has many dog qualities and is very sensitive about it.
Stan, while he does not like to admit it, is also part cat and blames the fact that his dog ancestor`` married'' his one cat ancestor because it was the 1970s.
Stan has a beloved toy monkey named Robert who is his companion. Grandma James found Robert while cleaning the family room and announced that the toy was so
disgustingly filthy, it was going straight to the trash.
</item 63>

<item 64>
Christopher Knights
Christopher Knights is an English voice actor, film editor and camera operator best known for providing the voice of Private the Penguin in Madagascar. He
worked on several DreamWorks films Shrek, Shrek 2, Shrek the Third and Shrek 4 - D. He started his filming career at Amblimation studios and worked on We're
Back! A Dinosaur's Story and Balto. When he joined DreamWorks he not only started his editing career but also his acting career. He worked on the Shrek series
as an associate editor and voice of the Three Blind Mice and Thelonious, Lord Farquad's Henchman. He worked many times with another English cameraman and voice
actor, Simon J. Smith.
</item 64>

<item 65>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Antonio Banderas as Burger Beard the Pirate Clancy Brown as the voice of
Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill
Fagerbakke as the voice of Patrick Star / Mr. Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr.
Krabs' arch - rival and Karen's husband Jill Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy
Cheeks / The Rodent, a squirrel from Texas Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs,
a teenage whale who is Mr.
</item 65>

<item 66>
Chef (South Park)
Jerome ``Chef ''McElroy is a cartoon character on the Comedy Central series South Park who was voiced by Isaac Hayes. A cafeteria worker at the local elementary
school in the town of South Park, Colorado, Chef is generally portrayed as more level - headed than the other adult residents of the town, and sympathetic to
the children. His guidance is often sought by the show's core group of child protagonists -- Eric Cartman, Stan Marsh, Kyle Broflovski, and Kenny McCormick --
as he is usually the only adult whom they consistently trusted. To an inadvertent fault, he frequently gives inappropriate advice, usually in the non sequitur
form of a lascivious soul song.
</item 66>

<item 67>
Boomhauer
Jeffrey Dexter ``Jeff ''Boomhauer III, commonly referred to as Boomhauer, is a fictional character in the Fox animated series King of the Hill. The character is
voiced by series creator Mike Judge, and is best known for his fast - paced voice and nearly incomprehensible speech.
</item 67>

<item 68>
How I Met Your Mother
Bob Saget as Future Ted Mosby (voice only, uncredited), Ted's future self, telling his children the story of how he met their mother, in the year 2030.
</item 68>

<item 69>
Meg Griffin
Meg debuted on television when Family Guy debuted on Fox on January 31, 1999, with the episode ``Death Has a Shadow ''. Originally voiced by Lacey Chabert
during the first season, she has been voiced by Mila Kunis since season 2, although Chabert returned to voice Meg in`` Yug Ylimaf'' and ``Back to the Pilot ''.
</item 69>

<item 70>
Liliana Mumy
Her father is actor Bill Mumy. Among his many roles, her father appeared as a child in the 1961 The Twilight Zone episode ``It's a Good Life '', and Liliana
appeared with her father, as his child, in the revival series' 2003 sequel episode`` It's Still a Good Life''. She currently voices Beth Tezuka, in the animated
web series Bravest Warriors and Leni Loud in the Nickelodeon TV series The Loud House, and has been joined by her father on some episodes of both shows.
</item 70>

<item 71>
Herbert (Family Guy)
John Herbert Family Guy character First appearance ``To Love and Die in Dixie ''Created by Seth MacFarlane Voiced by Mike Henry Information Full name John
Herbert Gender Male Occupation U.S Army Air force pilot in World War II Nationality American
</item 71>

<item 72>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Clancy Brown as the voice of Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and
Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill Fagerbakke as the voice of Patrick Star / Mr.
Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr. Krabs' arch - rival and Karen's husband Jill
Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy Cheeks / The Rodent, a squirrel from Texas
Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs, a teenage whale who is Mr.
</item 72>

<item 73>
Big Stan
Big Stan is a 2007 American prison comedy directed and produced by Rob Schneider, who also starred in the film. The film co-stars Jennifer Morrison, Scott
Wilson and David Carradine. The film also features Henry Gibson in his final role. Although released in some markets during the fall of 2008, it was released
straight to DVD in the U.S. on March 24, 2009. It debuted at number 17 on the DVD rental charts of March 23–30, 2009. On the radio show "Loveline", Schneider
stated that this film will be an "anti-man-raping" film — referring to prison rape.
</item 73>

<item 74>
Roger Carel
Roger Carel (born Roger Bancharel; 14 August 1927) is a French actor and voice talent, known for his recurring film roles as Asterix, the French voice of "Star
Wars'" C-3PO, and the French voice of Winnie-the-Pooh, Piglet, and Rabbit in Winnie the Pooh. He is also dubbing David Suchet as Hercule Poirot in Agatha
Christie's Poirot. He also voiced Wally Gator, Mickey Mouse, Yogi Bear, Kermit the Frog, Heathcliff, Foghorn Leghorn, ALF and many other famous characters in
French. He was born in Paris, France.
</item 74>

<item 75>
List of Family Guy cast members
Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show.
MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she
claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a
lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty
and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
</item 75>

<item 76>
John de Lancie
John de Lancie (born March 20, 1948) is an American actor, comedian, director, producer, writer, singer, musician, and voice artist, best known for his role as
Q in Star Trek: The Next Generation (1987 -- 94), Star Trek: Deep Space Nine (1993 -- 99), and Star Trek: Voyager (1995 -- 2001) and the voice of Discord in My
Little Pony: Friendship Is Magic (2010 -- present).
</item 76>

<item 77>
Clancy Brown
Clarence J. ``Clancy ''Brown III (born January 5, 1959) is an American actor and voice actor known for his roles as the Kurgan in the fantasy film Highlander
(1986), Captain Byron Hadley in the prison drama film The Shawshank Redemption (1994) and Brother Justin Crowe in the television series Carnivàle (2003 --
2005). Brown has also provided his voice to many films, television series, and video games, including Lex Luthor in various media, Doctor Neo Cortex in the
Crash Bandicoot video game series, and Mr. Krabs in the animated series SpongeBob SquarePants.
</item 77>

<item 78>
Christopher Masterson
Christopher Kennedy Masterson (born January 22, 1980) is an American actor and disc jockey known best for his role as Francis on Malcolm in the Middle. He is
the younger brother of That '70s Show cast member Danny Masterson, older brother of The Walking Dead cast member Alanna Masterson, and older brother of Last Man
Standing cast member Jordan Masterson.
</item 78>

<item 79>
Meg Griffin
Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth
MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school
student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano
(ex-fiancé) Nationality American
</item 79>

<item 80>
Family Guy (season 7)
Family Guy's seventh season first aired on the Fox network in sixteen episodes from September 28, 2008 to May 17, 2009 before being released as two DVD box sets
and syndicated. The animated television series follows the dysfunctional Griffin family (father Peter, mother Lois, daughter Meg, son Chris, baby Stewie and
their anthropomorphic dog Brian), who reside in the town of Quahog. The show features the voices of series creator Seth MacFarlane, Alex Borstein, Seth Green,
and Mila Kunis in the roles of the Griffin family. The executive producers for the seventh season were MacFarlane, Danny Smith, David Goodman and Chris
Sheridan. Goodman and Sheridan served as showrunners for season seven.
</item 80>

<item 81>
Randy and Sharon Marsh
Randy Marsh and Sharon Marsh (née Kimble) are fictional characters in the animated television series "South Park". They are the most prominent set of parents on
the show and a middle-class married couple who raise their 10-year-old son Stan and 13-year-old daughter Shelly in the fictional town of South Park, Colorado.
Their first names are derived from the first names of series co-creator Trey Parker's parents, and Parker describes Randy as "the biggest dingbat in the entire
show". According to the season 16 episode "Reverse Cowgirl", the Marsh home address is 260 Avenidas de los Mexicanos.
</item 81>

<item 82>
Not What He Seems
"Not What He Seems" is the eleventh episode of the second season of the American animated television series "Gravity Falls", created by Alex Hirsch. The episode
was written by Shion Takeuchi, Josh Weinstein, Jeff Rowe, Matt Chapman, and Hirsch, and directed by Stephen Sandoval. The series follows twelve-year-old twins
Dipper (voiced by Jason Ritter) and Mabel Pines (voiced by Kristen Schaal), who stay for the summer with their great uncle Grunkle Stan (voiced by Hirsch) in a
tourist trap called the Mystery Shack, set within the fictional town of Gravity Falls, Oregon. In this episode, Dipper and Mabel begin to question who Stan
really is after officers arrest him for stealing chemical waste. The episode, which breaks the show's status quo by introducing Stan's long-lost twin brother,
ends with a cliffhanger to the second half of the season.
</item 82>

<item 83>
Peggy Olson
At the end of Season 1, which takes place just before Thanksgiving 1960, Peggy is promoted to Junior Copywriter, heading up the new Clearasil account. Just
after receiving the promotion, Peggy begins experiencing severe abdominal pain; she attributes it to a ``bad sandwich ''from the office cart and heads to St.
Mary's Hospital in Brooklyn. She is shocked and in denial when informed she's actually in labor. As she gets up to leave, she collapses, and the hospital staff
moves her into a hospital room in labor and delivery. She gives birth to a healthy baby boy, whom she refuses to hold or look at.
</item 83>

<item 84>
Gavin & Stacey
The show was produced by Baby Cow Productions for BBC Wales. It ran for a total of 20 episodes; these were broadcast from 13 May 2007 to 1 January 2010,
comprising three series and two Christmas specials. Initially, the series was shown on BBC Three, but a growing following meant that it was subsequently moved
to BBC Two, and finally BBC One. The last episodes of the final series formed a significant part of the prime time BBC seasonal programming, and were broadcast
on Christmas Day 2009 and New Year's Day 2010.
</item 84>

<item 85>
Kidnapping of Colleen Stan
In 1996, American rock band Elysian Fields released a song titled ``Jack in the Box ''for their debut studio album, Bleed Your Cedar, which was made available
for purchase that same year. Its lyrical content delves into Stan's experience of being imprisoned by Cameron in the box under the bed he shared with his wife,
and alludes to the power he had over her. The case inspired the name for Richard Ramirez's Texas experimental noise group Black Leather Jesus. In 2012, a short
opera piece composed by Patrik Jarlestam and Jonas Bernander was based on the kidnapping, and premiered in Stockholm, Sweden under the name of Den 4444: e dagen
(The 4444th day). Additionally, the main plot of The Poughkeepsie Tapes (2007) was based on this case. An updated version of Stan's story, Colleen Stan, The
Simple Gifts of Life by Jim Green, was published in 2009. On September 10, 2016, a television movie based on the case titled Girl in the Box premiered on
Lifetime Network; the movie was followed by a two - hour documentary called Colleen Stan: Girl in the Box.
</item 85>

<item 86>
Patrick Bergin
Patrick Connolly Bergin (born 4 February 1951) is an Irish actor perhaps best known for his leading role opposite Julia Roberts in Sleeping with the Enemy
(1991) and for playing the villainous Aidan Maguire in the BBC soap EastEnders (2017 -- present).
</item 86>

<item 87>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 87>

<item 88>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 88>

<item 89>
The Cleveland Show
Sanaa Lathan voices Donna Tubbs, the wife of Cleveland, stepmother of Cleveland Brown Jr., and mother of Roberta and Rallo Tubbs. In developing the character,
Lathan said that the producers ``wanted her to be educated, but to have some edge. ''Prior to voicing Donna, Lathan had only one other voice credit in a
relatively low - budget film entitled The Golden Blaze. In addition to the show, she also primarily worked as an actress in such films as Alien vs. Predator,
Love & Basketball and The Family That Preys.
</item 89>

<item 90>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' animated feature film The Lion King (1994). The character is voiced by Jeremy Irons while his
singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his singing voice. Subsequently,
Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in which he is voiced entirely by Cummings, and has a non
speaking role in The Lion King 11⁄2 as well as appearing in the Broadway musical adaptation of the film, in which the role of Scar was originated by John
Vickery.
</item 90>

<item 91>
Patrick Stewart
In the 1980s, Stewart began working in American television and film, with roles such as Captain Jean - Luc Picard in Star Trek: The Next Generation and its
successor films, as Professor Charles Xavier in the X-Men series of superhero movies, the lead of the Starz TV series Blunt Talk, and voice roles such as CIA
Deputy Director Avery Bullock in American Dad! and the poo emoji in The Emoji Movie. Having remained with the Royal Shakespeare Company, in 2008 Stewart played
King Claudius in Hamlet on the West End and won a second Olivier Award.
</item 91>

<item 92>
Jim Cornelison
James Cornelison (born June 20, 1964) is a professional singer who sings ``The Star - Spangled Banner ''and`` O Canada'' at the beginning of home games for the
Chicago Blackhawks and he is accompanied by organist Frank Pellico. Cornelison started singing the anthem for the Blackhawks part - time in 1996; he has been
singing the national anthem for the Blackhawks full - time since 2007. He has also performed the anthem before Chicago Bears home games at Soldier Field during
the 2010 - 11 NFL playoffs, as well as the 2011 season opener against the Atlanta Falcons, which fell on the tenth anniversary of the September 11 attacks.
</item 92>

<item 93>
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 93>

<item 94>
Captain America: The Winter Soldier
Principal photography began on April 1, 2013, at the Raleigh Manhattan Beach Studios in Los Angeles, under the working title Freezer Burn. Scenes taking place
on the Lemurian Star were filmed on the Sea Launch Commander, docked in Long Beach, California. In early May, Dominic Cooper confirmed he would return as Howard
Stark. On May 14, 2013, production moved to Washington, D.C. with filming taking place at the National Mall and the Theodore Roosevelt Bridge. The following
day, Garry Shandling was spotted on set reprising his Iron Man 2 role of Senator Stern. Other filming locations in Washington, D.C. included the Willard Hotel
and Dupont Circle.
</item 94>

<item 95>
Arnaud Joyet
Arnaud Joyet (born 3 April 1974) is a French singer, musician, comedian and theatre director. He plays Stan in the series "Hero Corp".
</item 95>

<item 96>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 96>

<item 97>
Pitch Perfect 3
The Bellas are left in disgrace after the incident with no hopes of winning the competition until Stacie calls the girls to inform she has given birth to a baby
girl and named her Bella. This motivates the Bellas to just perform their hearts out without trying to win. Back at the USO competition, the Bellas perform
tremendously to adoring crowds through different performances, repairing their reputation and chances to win in the process. Fergus is accepted by Amy, who
believes he came to one of their performances to see her. He accidentally reveals that he has not seen her perform at all, while confessing that he is only
trying to acquire an offshore account Amy's mother set up which contains US $180 million. After Amy shuts out Fergus again, Chicago and Zeke escort her away
from her father, who swears revenge on her. Meanwhile, only Beca is asked personally by DJ Khaled to open for him, disregarding the other Bellas. Beca politely
declines the offer and leaves to her room. Later, the Bellas are taken away by a Frenchman in a dark grey van out onto a yacht in a nearby harbor.
</item 97>

<item 98>
John Kassir
John Kassir (born October 24, 1957) is an American actor and voice actor. He is known as the voice of the Crypt Keeper in HBO's Tales from the Crypt franchise.
Kassir is also known for his role as Ralph in the Off - Broadway show Reefer Madness, as well as its film adaptation, as well as his voice over work as Buster
Bunny (taking over for Charlie Adler late in the final season of Tiny Toon Adventures), Ray ``Raymundo ''Rocket on Rocket Power, the mischievous raccoon Meeko
in Pocahontas and its direct - to - video sequel, Jibolba in the Tak and the Power of Juju video game series, Pete Puma in The Looney Tunes Show, and Deadpool
in X-Men Legends II: Rise of Apocalypse and the Marvel: Ultimate Alliance series. He has also done the voice of Rizzo for the Spyro game, Skylanders: Spyro's
Adventure, and voiced Ghost Roaster in Skylanders: Giants, as well as Short Cut in Skylanders: Trap Team and Pit Boss in Skylanders: Imaginators.
</item 98>

<item 99>
John Viener
John D. Viener (born July 10, 1972) is an American actor, voice actor, writer, and comedian. Viener was born in New York City, New York. He is a writer and
producer on the television series "Family Guy", where he also voices many miscellaneous characters.
</item 99>

<item 100>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 100>
=== END ITEM id=bbd2eccceca402f9 ===
