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

=== ITEM id=36f593e83c027d0b ===
Gold sentences and facts:
Sentence 0: Wizards of Waverly Place Season 4 episodes No . overall No. in season Title Directed by Written by Original air date Prod . code U.S. viewers ( millions ) 80 `` Alex Tells the World '' Victor Gonzalez Gigi McCreery & Perry Rein November 12 , 2010 ( 2010 - 11 - 12 ) 401 4.1 The Russos and Mason finally make it back home , but their wizard powers are still gone . While the family wants to stay quiet , Alex believes that they should take action , so she reveals that they are wizards to reporters and tells them that a group of wizards are being held captive by the government . As she urges them to spread the word , Professor Crumbs appears and tells her that everything that had happened was a test that she failed miserably and orders her to Wizard Court for exposing wizardry to the world . Justin is also ordered to attend because he exposed magic to Agent Lamwood , who was a creation from Professor Crumbs ' mind . The judges rule Alex and Justin guilty , and Professor Crumbs sentences them both to be demoted to level one in the Family Wizard Competition , making them behind Max by two levels . Meanwhile , Max sets up traps in the Sub Station for the `` government '' , but ends up falling for one of them . Special guest star : Gregg Sulkin as Mason Guest star : Ian Abercrombie as Professor Crumbs 81 `` Alex Gives Up '' Victor Gonzalez Todd J. Greenwald November 27 , 2010 ( 2010 - 11 - 27 ) 402 N / A Alex decides to give up the wizard competition to spend more time with Mason and thinks that it does not matter since Max is all the way in the lead , but Chancellor Tootietootie tells Alex that non-wizards and werewolves can not date , because the werewolf always eats the human . Max 's picture on the front of Future Wizards magazine attracts the daughter of a family of Cucuys ( mythical Latino monster ) and they invite him to a dinner party on their yacht . Alex comes up with a scheme to invite Chancellor Tootietootie to the Cucuy party in hopes of getting him to appeal the law against werewolves and mortals dating . Lisa Cucuy finds out that Mason is a werewolf and decides that she wants him instead of Max . Alex gets jealous when Lisa flirts with Mason , so Alex says embarrassing things about Mason to everyone on the yacht so that he will be mad enough to turn into a werewolf . Carlos and Julie Cucuy jump off the boat as Cucuys are scared of werewolves . Jerry jumps off after them . Alex tells Lisa that she can get off the boat the easy way or her way . Once Lisa jumps off the boat , Chancellor Tootietootie says that their case will not be appealed as by Mason turning into a werewolf proved his point that they are dangerous . In the end , Alex and Mason have to break up to be friends and Harper finishes writing her first novel based on the werewolf - wizard relationship . Jerry tries to get Harper to help him out of the water but accidentally grabs her just finished novel , which causes him to fall back into the water . Meanwhile , Justin tutors a class of delinquent wizards in an attempt to gain a level to re-enter the Wizard Competition . Special guest star : Gregg Sulkin as Mason Guest stars : Andy Kindler as Chancellor Tootietootie , Frank Pacheco as Felix , David Barrera as Carlos Cucuy , Roxana Brusso as Julie Cucuy , Samantha Boscarino as Lisa Cucuy , Kari Wahlgren as Helen 82 `` Lucky Charmed '' Victor Gonzalez Justin Varava December 10 , 2010 ( 2010 - 12 - 10 ) 403 3.0 Harper tries teaching Alex how to live without magic , but the strain of taking responsibility for her actions instead of using magic causes a disagreement between the two best friends when Alex gets in big trouble for crashing Mr. Laritate 's car . As punishment , Alex has to clean the school 's garbage cans . Mr. Laritate forgives Alex after seeing how the crash influenced her , and Alex realizes that she will be okay without magic . Wanting to thank Harper , Alex uses Mr. Laritate 's lucky life - saving hula girl figurine , Leilani , for luck , as Mr. Laritate does . During Harper 's driving test , Alex turns into the hula girl and guides Harper through the test , knowing that she might fail . In the end , Harper passes her test . Meanwhile , Jerry wants to pass on the wizard family robe to Max , but Justin has a hard time letting go of it . Guest stars : Bill Chott as Mr. Laritate , Julio Oscar Mechoso as DMV Instructor Absent : Maria Canals Barrera as Theresa Russo 83 `` Journey to the Center of Mason '' Robbie Countryman Peter Dirksen December 17 , 2010 ( 2010 - 12 - 17 ) 404 N / A After she finds out that she will lose her powers , Alex can no longer date Mason , so they decide to try being best friends instead . After watching a film at the theaters , Harper , Alex , and Mason go home , Dean , who was Alex 's Ex-Boyfriend comes and asks Alex to get back together with him . Mason gets jealous . When Dean brings a gift for Alex , Mason then asks what Alex 's relationship is with Dean , and Max tells him that Dean and Alex used to date , making Mason more jealous . Mason then turns into a werewolf and eats Dean . Alex , Justin , and Max come up with a solution to turn Justin 's toy Captain Jim Bob submarine big and go in it . They then shrink it and go into Mason 's mouth . While there , Alex , Max , and Justin see Mason 's thoughts , which are all of Alex . They get Dean out , and Alex , when Harper , Max , and Justin leave , Alex tells Dean that he was knocked out and the doctor 's solution was for them all to dress up as cows . Dean then gives her his offer once again : he wants to get back with her . Alex tells him ' no ' , and then gets back together with Mason , with deciding to get back to the Wizard Competition . Special guest star : Gregg Sulkin as Mason Guest stars : Daniel Samonas as Dean , Frank Pacheco as Felix , Shoshana Bush as Tyler 84 5 `` Three Maxes and a Little Lady '' Victor Gonzalez Richard Goodman January 7 , 2011 ( 2011 - 01 - 07 ) 405 4.0 Alex joins Justin 's wizard class to try to move up in the competition . Max joins a sophisticated wizard society . They suggest he move the wizard competition up and he moves it to a few days away . Max quits the society because he finds out that they are taking advantage of him . Alex and Justin transform into Max in an attempt to change the date of the family wizard competition back to its original date and succeed . In the end of the episode they accidentally turn Max indefinitely into a little girl . Guest stars : Bailee Madison as Maxine , Frank Pacheco as Felix , Kari Wahlgren as Helen , Shane Harper as Fidel Note : Bailee Madison begins her recurring role as Maxine , the female Max in this episode . Jake T. Austin was absent in four other episodes and returns at the end of the tenth episode `` Back to Max '' . 85 6 `` Daddy 's Little Girl '' Robbie Countryman Gigi McCreery & Perry Rein January 21 , 2011 ( 2011 - 01 - 21 ) 406 3.4 With Max still a little girl , their parents pay more attention to Max ( Maxine ) , and Alex becomes jealous . Justin takes Maxine to her ( Max 's ) karate class and Maxine kicks Justin 's butt . After the class , Alex decides to make Jerry 's favorite sandwich in order to win his love back , but Maxine comes along with Justin , announcing that she beat Justin in karate , and Jerry immediately falls for her cuteness again . More jealous than ever , Alex comes back with Justin to Maxine 's karate class with their parents , having a slight idea of knowing how to change Maxine back to Max . They cast spells on Maxine , Justin using the spell he used on Max that turned him into Maxine , and Alex using the reverse spell . Unfortunately , it only makes Maxine cuter , which makes her furious . Instead of going against the person she was supposed to , she demands that she kicks either Alex or Justin 's butt . Justin goes against her , but seeing that he would lose , Alex casts a spell on Justin to make him a karate master . Too fast for Maxine , Justin beats her , and Maxine is hurt ( physically ) . Jerry and Theresa rush to her side , caring for Maxine more than they care that Justin beat Maxine in karate . Justin leaves , and Alex leaves after him , heartbroken . Back at home , Jerry tells Alex that he fell for Maxine because she reminded him of Alex when she was little and they bond again . Meanwhile , Zeke thinks the Russos hate him , but really it was just Harper 's alibi in order to keep him away from the Sub Station so as not to make him suspicious about Max 's disappearance and Maxine 's appearance . Guest stars : Bailee Madison as Maxine , Dan Benson as Zeke , Lanny Joon as Sensei Absent : Jake T. Austin as Max Russo 86 7 `` Everything 's Rosie for Justin '' Victor Gonzalez Justin Varava February 4 , 2011 ( 2011 - 02 - 04 ) 407 3.9 Justin and his delinquent class have a wizard wand dance assessment to do which will get them back in Wiztech . A new student named Rosie joins , whom Justin falls madly in love with to later find out that she is an Angel . Meanwhile , Jerry , Teresa , and Harper try to think of ideas of how to get more people to come to their restaurant . Harper makes cards which customers get hole punched each time they buy a sandwich ; when you get 9 hole punches , they get a free sandwich . Contrary to the original purpose , one man punches his own card , demands a free sandwich , and then brings dozens of people into the restaurant , who also have pre-punched cards . Maxine uses her charming cuteness to convince the customers to not exploit her parents . Meanwhile , Justin kicks Rosie out of his class so that it does not fail the wizard dance assessment . Sympathizing , Alex gets Rosie to rejoin the class and puts a copycat spell on her so that Rosie can mimic Alex 's move and pass the class . The assessment ends in disaster when a squirrel - frog attaches itself to Alex 's foot , and Rosie reveals herself to be an angel . The class fails , but Justin starts dating Rosie . Guest stars : Bailee Madison as Maxine , Frank Pacheco as Felix , Leven Rambin as Rosie , Diane Delano as Penny , Chris Coppola as Customer , Cameron Sanders as Nelvis Absent : Jake T. Austin as Max Russo 87 8 `` Dancing with Angels '' Victor Gonzalez Richard Goodman February 11 , 2011 ( 2011 - 02 - 11 ) 408 4.5 Justin and Rosie start dating but when their date gets ruined , they want a second date . Alex suggests an Angel Club in Los Angeles , but Rosie says that only Angels are allowed . Maxine will not tell their parents as long as Alex brings her back an Ozzy Osbourne stone . After Justin , Harper and Alex sneak in along with Rosie , Zeedrik asks them if they are angels and they say they are . Back at the sub shop , Theresa and Jerry question Maxine to find out where Justin , Alex and Harper are , and Maxine does not say , so they force her to join a Pageant in order for her to tell them where they are . Things get bad at the angel club when Alex and Harper can not fly , until Justin secretly pulls out his wand and gives Harper flying powers . Zeedrik still questions them by giving them a test to sing while playing the harp . Though Alex , Justin , and Harper fail to do so , they are accepted as `` angels '' until the key - chain of Ozzy Osbourne 's star reverts to normal . Zeedrik believes they are really angels of darkness , causing everyone in the club to run off , even Rosie . Rosie comes back at the end of the episode to comfort Justin , but when they both look over the city , Rosie 's wings are shown to be black , the color of an angel of darkness ' wings , but Justin does not see because he is looking forward . Meanwhile , Maxine ends up winning the beauty pageant , making Jerry and Theresa celebrate . Guest stars : Bailee Madison as Maxine , Leven Rambin as Rosie , Ransford Doherty as Zeedrik Absent : Jake T. Austin as Max Russo 88 9 `` Wizards vs. Angels '' Victor Gonzalez Vince Cheung & Ben Montanio February 18 , 2011 ( 2011 - 02 - 18 ) 409 -- 410 5.1 Rosie is an Angel of Darkness , and has been tricking Justin all along to make him evil . Alex finds out , with the help of Tina ( a guardian angel in training trying to earn her wings ) that Rosie is an Angel of Darkness . Justin crosses over to the dark side with Rosie , steals the `` moral compass '' , and gives it to Gorog , so Gorog can turn the compass from good to bad , so that the world will be covered in darkness and every human being will be corrupted . Rosie tries to get Justin to run away and save him , because Gorog wants to destroy him , but Justin refuses to leave , stating that he is no longer a wizard but an Angel of Darkness and breaks his wand in halves . Alex tries to convince Justin that he is a wizard , a good wizard and not an Angel of Darkness . Meanwhile , Maxine is enrolled in Tribeca Prep , since she is participating in a `` cousin exchange program . '' After her first day of school , Maxine laments that she has no friends , which leads Harper to insist Maxine have a slumber party ( which is really what Harper wants because she has never had a slumber party ) , that eventually becomes a disaster . Tina reveals that Rosie was a good angel , and her teacher however , Gorog reached her before her transport arrived and corrupted her . Alex and Tina go to the Dark Realm to save Justin . Alex borrows a pair of wings from the guardian angels . Alex takes the Moral Compass and tries to turn it to good but Justin stops her and then Rosie used her good angel side and they fly up and when they land , Justin turns the compass to good . Tina and Alex take it and run . When Rosie and Justin kiss , Rosie turns into a good angel ( with white wings ) , and Justin loses the dark wings . Guest stars : Bill Chott as Mr. Laritate , Bailee Madison as Maxine , Leven Rambin as Rosie , John Rubinstein as Gorog , China McClain as Tina , Amy Tolsky as Florence Note : This is a one - hour special . Absent : Jake T. Austin as Max Russo 89 10 `` Back To Max '' Guy Distad Todd J. Greenwald March 11 , 2011 ( 2011 - 03 - 11 ) 411 3.7 Justin invites Professor Crumbs to check on his delinquent wizards class , to see how their wizard training is progressing . During the conversation , Maxine interrupts , causing Alex and Justin to panic since they do not know how to explain `` Maxine '' , and they try to find a way to turn Maxine back to Max . Meanwhile , Harper takes a role in the school 's `` Spirit of America '' play , only to be replaced by Maxine . Guest stars : Bill Chott as Mr. Laritate , Ian Abercrombie as Professor Crumbs , Bailee Madison as Maxine , Cameron Sanders as Nelvis , LJ Benet as Little Crumbs , Jackie Evancho as Choir Girl Note : Jake T. Austin returns as Max near the end of the episode . Bailee Madison marks her final appearance as Maxine in this episode . 90 11 `` Zeke Finds Out '' David DeLuise Peter Dirksen April 8 , 2011 ( 2011 - 04 - 08 ) 412 3.0 When Alex gets bored of Zeke 's failing magic tricks , she decides to use magic to make Zeke 's tricks come true . Everything goes downhill when Zeke tells Harper he believes he is a wizard and is now booking a magic act at the sub station for a kid 's birthday party . Since Justin and Harper are tired of Alex ruining things all the time , they decide to leave everything up to her . Harper , not wanting to let Zeke make a fool of himself , tells Alex to tell Zeke the truth about wizards , but she is reluctant to , as exposing wizardry to another mortal could get her kicked out of the wizard competition forever if anyone finds out . Zeke goes on with his belief that he is a `` wizard '' , but he finds out Harper is keeping a secret from him so he breaks up with her . Alex realizes what a mess she created and on the day of Zeke 's magic act , she makes Harper disappear before she can expose wizardry to Zeke , which freaks him out . The Russos really are in deep waters when Zeke is going to saw Max in half with a real saw for his next act , so Justin takes matters into his own hands and freezes everyone except for himself and Zeke . Justin tells Zeke that he is a wizard , not Zeke , and that he did everything . Still not believing him , he flashes Zeke into their lair and unveils the secret to him . They go back outside and tell Harper and Alex who are fighting , that Zeke now knows about the existence of wizards , but he promises he will never tell anyone . Zeke and Harper reconcile their relationship and Alex and Harper apologize and make up with each other . Guest stars : Dan Benson as Zeke , Maurice G. Smith as Big Mitch Absent : Maria Canals Barrera as Theresa Russo , David DeLuise as Jerry Russo 91 12 `` Magic Unmasked '' David DeLuise Justin Varava May 13 , 2011 ( 2011 - 05 - 13 ) 413 2.7 When a former legendary Luchador `` Muy Macho '' visits the Sub Station , Alex finds out that she was the reason why he quit lucha libre ( wrestling ) , so she tries to make it up to him by arranging a lucha libre match with him and Jerry to restore his honor . Meanwhile , Zeke asks too many questions about wizardry , so Justin offers to grant him one magical wish if he promised he would stop questioning him about magic . Unfortunately , Zeke 's wish is to defeat Muy Macho in the match . Max pretends to like Talia 's hobbies , but does not enjoy them . Guest stars : Dan Benson as Zeke , Valente Rodriguez as Muy Macho , McKaley Miller as Talia 92 13 `` Meet the Werewolves '' Victor Gonzalez David Henrie June 17 , 2011 ( 2011 - 06 - 17 ) 415 4.0 When Alex asks Mason if she can meet his parents , Mason shows his fake parents and she finds out soon after . She gets upset at Mason and demands him to take her to his real parents . Mason takes her to the Autumn Moon Feast ( werewolf holiday ) to meet his parents . Soon after that Alex finds out he told his parents that she is a werewolf and is frustrated . She uses a spell to change herself and Harper into werewolves . She tries to be the worst werewolf possible in front of Mason 's parents during the feast . In the end Mason 's parents like her as a werewolf and she says to him that they do not know the real her . She begins to leave and he says that he truly loves Alex to his parents and that she is a wizard . She changes back to a wizard and Mason turns back to human form . After the parents find out they try to eat her and Mason and Alex make a near escape . Meanwhile Max makes his parents ' food taste like kid food in order to make it taste good . Afterwards Jerry and Theresa eat it , and as a result they act like little kids . Justin thinks he will have to fix it but Max comments on how he does not need help , as he will be the future family wizard . Max uses another spell on cookies to make them older , but they turn into teenagers . Finally , Justin uses a spell on a pizza to turn them back into their regular selves . Special guest star : Gregg Sulkin as Mason Guest stars : Harry Van Gorkum as Grant Greybeck , Robin Riker as Linda Greybeck , Marianne Muellerleile as Molly , Eric Zuckerman as Bill 93 14 `` Beast Tamer '' Victor Gonzalez Gigi McCreery & Perry Rein June 24 , 2011 ( 2011 - 06 - 24 ) 416 4.0 When Alex , Justin and Max win four tickets to the `` Beast Bowl '' , the tickets are delivered by Beast Tamer Chase Riprock , who begins flirting with Alex and invites the group for a pre-bowl tour . Alex invites Mason to go with them but he says he can not . During the tour , despite Chase 's warnings , Justin attempts to tame the beast so that Max can have his photo taken with the beast , but both are caught and banned from the event . Chase tries to kiss Alex but she rejects him and returns to the mortal world where she finds Mason coming out a hardware store . Mason is evasive about his plans , which involve making an anniversary present for Alex , so Alex returns to the Beast Bowl. Harper tells Mason that Chase likes Alex and urges him to surprise her with the gift at the Beast Bowl . Meanwhile , Justin and Max return to the Beast Bowl disguised as beast taming clowns where they allow the beast to escape and snatch Alex who throws the whip to Chase . Chase tames the beast who drops Alex and Mason is able to reveal his gift , which is a sculpture of himself and Alex. Alex and Mason leave together , with the sculpture . Special guest star : Gregg Sulkin as Mason Guest star : Nick Roux as Chase Absent : Maria Canals Barrera as Theresa Russo , David DeLuise as Jerry Russo 94 15 `` Wizard of the Year '' Victor Gonzalez Richard Goodman July 8 , 2011 ( 2011 - 07 - 08 ) 417 3.6 Alex has been crowned Wizard of the Year after saving the world from dark angels , as well as being reinstated in the Wizard Competition , and a banquet honoring her achievement is hosted . With paparazzi in tow , Chase Riprock visits the lair to congratulate Alex . As he leaves , Keith Keith hounds them about being in a romantic relationship , to which Alex states she already has a boyfriend . Later , Mason and Alex watch his gossip segment , and to their horror , Keith Keith confirms that Chase and Alex are dating . For Alex winning Wizard of the Year , the Russo family must record a holographic video congratulating Alex . However , much to Justin 's displeasure , Justin 's video instead only contains him complaining about Alex . The night of the awards banquet , Mason stands Alex up , leaving her devastated . At the banquet , Chancellor TootieTootie tells Justin that his display of affection and pride for Alex may reinstate him into the competition , causing Justin to be frantic and do everything within his power to destroy the tape . Chase purposely invites himself to sit at the Russo 's table . However , Mason shows up late and sees Alex and Chase flirting together . A short battle ensues between Mason and Chase . Alex soon breaks up the fight , and is forced to choose either Mason or Chase . Appalled by both of their behaviors that evening , Alex chooses neither and breaks up with Mason . Special guest star : Gregg Sulkin as Mason Guest stars : Andy Kindler as Chancellor Tootietootie , Nick Roux as Chase , Justin Guarini as Keith Keith 95 16 `` Misfortune at the Beach '' Jody Margolin Hahn Vince Cheung & Ben Montanio July 24 , 2011 ( 2011 - 07 - 24 ) 420 3.5 The Russos head to the beach on an extremely hot day , and Harper hopes to enjoy reading her book while at the beach . The Russos come across Zelzar , a fortune - telling machine . Jerry warns the kids about Zelzar -- he is from the wizard world , and a wizard 's fortune really comes true . After Max and Justin receive good fortunes , Alex decides to get a fortune despite her father 's warning . However , her fortune says , `` Say good - bye to your life . '' Alex thinks nothing of it and proceeds to enjoy the day at the beach , but comes close to life - threatening situations multiple times . Alex , Justin , Max , and Harper make a compromise with Zelzar -- if they can extract him from the machine and let him enjoy a day at the beach , he will take back Alex 's fortune . Max replaces Zelzar , and Justin is forced to drive the beach - goers away from the machine ( as Max gives out silly fortunes about his new facial hair ) ; meanwhile , the girls help Zelzar fancy his day at the beach . In the end , Zelzar reveals that while he can not take away Alex 's fortune , he can give it to the next person . The next person happens to be a little girl , who gets Alex 's fortune . However , it is revealed that a man from Random Prize Giveaway shows up , saying : `` Say good - bye to your life because we 're randomly giving you one million dollars ! '' Guest stars : Michael Carbonaro as Zelzar , John J. York as Game Show Host 96 17 `` Wizards vs. Asteroid '' Victor Gonzalez Peter Dirksen August 19 , 2011 ( 2011 - 08 - 19 ) 418 3.6 When it is announced that a huge asteroid is hurtling towards the earth , the Russos decide to hide in the wizard world , but Alex , Justin , and Max change their minds and go into space to destroy the asteroid . Meanwhile , Alex finds out that she is not graduating high school , but when a small part of the asteroid hits the school , she gets a chance to graduate . Guest stars : Dan Benson as Zeke , Bill Chott as Mr. Laritate , Kristina Hayes as Reporter 97 18 `` Justin 's Back In '' Guy Distad Todd J. Greenwald August 26 , 2011 ( 2011 - 08 - 26 ) 419 3.2 Justin 's class of delinquent wizards has completed their studies , which means they are eligible to rejoin WizTech if they all pass their final evaluation . When they all fail , Alex suspects something is not right . The truth soon uncovered -- the class had actually passed , but the historian who checked the exams was revealed to be evil , and had lied about the exam scores . He tries to attack Justin 's class , so Justin must stop the historian , and save Alex. but one of the students in the class is able to stop him by pulling the most powerful wand in the wizard world out of a crystal ball and using it . This means that he is actually the descendant of a famous wizard who had previously been thought to have no living descendants . Justin 's class is revealed to have passed the final exam , so they are readmitted into WizTech and Justin is officially back in the family wizard competition . Meanwhile , Jerry and Theresa realize that they never saved any of Max 's childhood accomplishments , so they try to recreate them with the help of Harper . During the credits , it is revealed that Max had kept his favorite memories all along . Special guest star : Tim Conway as Cragmont Guest stars : Ian Abercrombie as Professor Crumbs , Frank Pacheco as Felix , Cameron Sanders as Nelvis 98 19 `` Alex the Puppetmaster '' Victor Gonzalez Gigi McCreery & Perry Rein September 16 , 2011 ( 2011 - 09 - 16 ) 421 3.0 Alex and Harper decide to do a puppet show to raise money for a new apartment and Zeke and Justin help them . But Alex forgets to write the lines for the show . Harper gets mad and decides to do a show of her own and makes her puppets act like the way Alex treats her . Alex makes Justin and Zeke puppets for her show and steals Harper 's crowd which makes Harper upset . Then Alex apologizes to Harper using the puppets . Meanwhile , Talia 's parents meet Theresa and Jerry for the first time , but it does not go well . Justin puts a spell on Talia 's parents to forget they ever meet Theresa and Jerry . They meet again , but this time they end up watching a 16 - hour play together . Special guest star : Joely Fisher as Meg Robinson Guest stars : Dan Benson as Zeke , James Urbaniak as Rob Robinson , McKaley Miller as Talia 99 20 `` My Two Harpers '' Victor Gonzalez Manny Basanese September 30 , 2011 ( 2011 - 09 - 30 ) 422 3.0 Harper and Zeke spend so much time together that Alex decides to make a Harper - clone . Justin comes with lots of different ideas to save money in the sub-shop and Max starts a fast - food restaurant in the wizard world . Guest star : Dan Benson as Zeke Absent : Maria Canals Barrera as Theresa Russo 100 21 `` Wizards of Apartment 13B '' Guy Distad Justin Varava October 7 , 2011 ( 2011 - 10 - 07 ) 423 3.5 Alex and Harper receive a flyer for a hotel . They meet the hotel 's owner , Dexter , who sells them Apartment 13B , which belongs to a floor for non-humans . They rent it , but Harper is forced to use a training wand that can only open things . Later at their apartment , they realize Mason lives on the floor . Mason will stop at nothing to win Alex back ; Alex tells him she does not want a boyfriend , but Mason is relentless . That night , Alex and Harper throw a party , where the whole floor comes , including Felix . Mason goes to the party and uses Harper 's wand to open Alex 's heart . However , she flirts with an ugly giant . Mason tries again , but makes Alex opens her heart to Felix . Meanwhile , Theresa and Jerry trick Justin into going to Alex 's apartment to drive him out of the house . When Justin arrives , he fixes Mason 's mistakes by resetting Harper 's wand and it is revealed that despite his actions , he misses Alex. Alex , freed from Mason 's spell , is angry at Mason , and Mason , deflated , leaves . Outside their door , Dexter turns into Gorog when no one is looking . He wants revenge . Max appears in the apartment , and when Harper and Alex kick him out , he encounters Gorog , who gives him a flyer for a free camp . Max accepts . Special guest star : Gregg Sulkin as Mason Guest stars : John Rubinstein as Gorog , Frank Pacheco as Felix , Fred Stoller as Dexter , Christopher Douglas Reed as Ogre Note : This is part 1 of a 4 - part arc and also the 100th episode . 101 22 `` Ghost Roommate '' David DeLuise Richard Goodman October 14 , 2011 ( 2011 - 10 - 14 ) 424 4.1 Alex and Harper have trouble paying the apartment bills , so Dexter recommends getting a roommate . Alex and Harper find a wealthy ghost named Lucy , who they let move in . Meanwhile , Justin orders a robot to help Zeke at the sub station , as Justin is busy studying for the wizard competition . The robot is lost in transit , but Dexter ( Gorog in disguise ) makes an evil robot to spy on Justin to pass information to Gorog . While Zeke and the robot are working , the robot asks him about Justin and the wizard competition , which confuses Zeke because no one had talked about it in front of the robot . Later that night , Lucy starts crying and explains that her boyfriend Donny had disappeared sixty years prior in a plane accident . Alex tries to set Lucy up with Justin , but he makes matters worse . Later , Lucy meets Mason and they go out on a long date , which makes Alex jealous . Meanwhile , the robot again asks Zeke about the wizard world and Zeke realizes that the robot might have a secret agenda . He tells Justin , who simply does not believe him and is ignorant of the situation because of his intensive studying . Because of her jealousy , Alex helps Lucy locate Donny , who had been stranded on an island in the Bermuda Triangle . They soon reconnect , but not after Alex realizes that she can not get back home , due to heavy magnetic currents interfering with her magic . Mason goes to save Alex after he finds out that she had left for the Bermuda Triangle . The robot attacks Justin and Zeke after they find him scanning the spell book . Mason and Alex manage to get off of the island using the Bermuda shorts given to them by Justin . The robot is shown giving Gorog the spell he needed that he got from the Russos . Special guest star : Gregg Sulkin as Mason Guest stars : Dan Benson as Zeke , Fred Stoller as Dexter , Josh Sussman as Hugh Normous , Linsey Godfrey as Lucy , Travis Caldwell as Donny , Michael Carbonaro as Robot Note : This is part 2 of a 4 - part arc . Absent : Jake T. Austin as Max Russo , Maria Canals Barrera as Theresa Russo , David DeLuise as Jerry Russo 102 23 `` Get Along , Little Zombie '' Victor Gonzalez Peter Dirksen October 21 , 2011 ( 2011 - 10 - 21 ) 425 3.4 Alex and Harper are going to their apartment when they run into Mr. Laritate , who also lives in the hotel . Felix tells Justin he broke his wand and Justin informs him that it 's fake , because he saw batteries in it . He concludes that someone stole Felix 's wand . Dexter is showing a zombie to the hall for magical creatures while he introduces them to Alex and Harper . Mason , who will stubbornly not stop asking Alex on a date , meets them in the elevator . When Alex ignores him , Mason messes with the buttons so he can spend more time with her and they land on the second floor . Justin tells Jerry that Felix lost his wand and Jerry tells them to use the abracadoobler wand app and Felix realizes that his wand is around the area . Meanwhile , because Mason messed with the buttons , all the humans have discovered the mysterious thirteenth floor . Alex lies and tells the humans that they accidentally got into a secret open house floor for the people in the hotel . Mr. Laritate , after all the other humans left , discovers the thirteenth floor too and sees Alex , Harper , and Mason . Mr. Laritate sees the zombie , Alex explains this is a haunted house , but Mr. Laritate does not believe them . The zombie bites Mr. Laritate and turns him into a zombie . They take him to their apartment while Alex looks for a spell to turn Mr. Laritate human again . Mr. Laritate runs away and Alex , Harper , and Mason suspect he went to the substation . Professor Crumbs questions Felix , who reveals the 13th floor to them , and Crumbs denies the existence of a `` 13th floor '' , so they go to investigate . At Waverly Place they 're throwing a festival while Alex tells Jerry what happened . Alex and Mason , trying to sneak the zombie into the substation , are forced into dance . They then , after Harper causes a distraction , take Laritate to the substation and give him a medicine from the wizard world that turns Laritate human . He remembers nothing and goes outside to dance . Alex kisses him on the cheek , and Mason suggests they just be friends . Alex gets back together with Mason . Crumbs tells Felix the floor should not exist . Harper , Mason , and Alex return to the thirteenth floor . Justin tells them that the floor does not exist . Crumbs thinks that there is evil going on . Dexter then comes with dark angel wings and it is revealed he stole Felix 's his wand . Dexter tricks Felix into turning to the dark side in return for the wand . Felix casts a spell that traps them all on the floor . Back at Waverly Place , Mr. Laritate is dancing while Jerry is selling chili , when Mr. Laritate gets one and gets water to get `` the burn '' out of his mouth . Special guest star : Gregg Sulkin as Mason Guest stars : Bill Chott as Mr. Laritate , Ian Abercrombie as Professor Crumbs , Frank Pacheco as Felix , Fred Stoller as Dexter , Regan Burns as Everett , Jane Carr as Martha St. Claire Note : This is part 3 of a 4 - part arc . Absent : Jake T. Austin as Max Russo , Maria Canals Barrera as Theresa Russo 103 24 `` Wizards vs. Everything '' Victor Gonzalez Gigi McCreery & Perry Rein October 28 , 2011 ( 2011 - 10 - 28 ) 426 3.4 The wizards of 13th floor come out and Alex explains Dexter 's evil . Dexter reveals himself as Gorog , and that he is trying to rebuild his army of darkness . Felix uses a spell that makes all the wizards from the 13th floor go with them , so they can make them all evil , all except Alex , Justin , and Harper , who are left behind . A trashcan tells them to go through it , however Alex ends up in the room again . Justin realizes only mortals can go through it . Alex convinces Harper into going through it , Harper then arrives in the wizard lair . Gorog takes the kidnapped wizards to his evil lair , where he plans to make them evil . He tricks Hugh Normous into becoming one of the evil wizards in his army . Professor Crumbs fakes becoming evil when Gorog plans on making him evil . Harper contacts Max and tells him about Gorog . Max arrives and suggests they look for spells in the wizard books . Gorog makes the wizard army to dig a hole to the atmosphere to the wizard world , so they can take over it . Gorog also tries to trick Mason into being one of the members in his army , but Mason refuses . Gorog tricks him into joining , however . Gorog then makes Felix send a black whole to suck Alex and Justin in it . Gorog gives the kidnapped wizards their wands so they can take over the wizard world , but Crumbs refuses to let them . Felix then gets rid of Crumbs on Gorog 's order . The black hole nearly sucks Alex and Justin when Crumbs arrives at the wizard lair . Max suggests they put a black hole in the wizard lair . Max goes in and rescues Alex and Justin . Crumbs tells them to use their magic to stop Gorog . They arrive at Gorog 's lair and attempt to destroy him , but Mason tries to convince Alex to join them . Gorog also reveals Juliet ( young again ) , Justin 's ex-girlfriend , and she convinces Justin to join . Alex also surrenders , and Max is forced to as well , the three then use their combined magic to get rid of Gorog , and all the supernatural beings are freed from his influence . Juliet and Justin get back together . Alex tricks Harper into moving in the Russos ' basement by making her think all the wizards and supernatural creatures , with no home , are going to stay . Special guest stars : Gregg Sulkin as Mason , Bridgit Mendler as Juliet van Heusen Guest stars : Ian Abercrombie as Professor Crumbs , John Rubinstein as Gorog , Frank Pacheco as Felix , Fred Stoller as Dexter , Josh Sussman as Hugh Normous , Christopher Douglas Reed as Ogre Note : This is part 4 of a 4 - part arc . Absent : Maria Canals Barrera as Theresa Russo , David DeLuise as Jerry Russo 104 25 `` Rock Around the Clock '' Guy Distad Robert Boesel November 4 , 2011 ( 2011 - 11 - 04 ) 414 3.8 The current landlord of the Russo 's building decides to sell the sub shop , evicting the Russos of the shop , as well as their apartment and lair , which contains their portal . Without the portal , the Russos will lose all contact with the Wizard world . So , the entire family ( along with Harper ) travel back to 1957 to stop Jerry 's father ( the previous owner of the shop ) from selling the shop to the landlord , so that they do not get evicted . Jerry 's father agrees not to sell the shop , and the Russos return to present day . However , they accidentally leave Harper behind when Harper is distracted by a woman with a poodle , and Harper suggests that the woman should put a picture of a poodle on her skirt , creating a poodle skirt , which were popular in the 1950s . Back in present day , the Russos ( who have not yet realized Harper 's absence ) find the sub shop obsolete , boarded up , and empty , with the subway car and the lair missing , too . The Russos realized that they have messed with the fabric of time , and something they did while time - traveling in 1957 must have created a ripple effect , and affected present day . While Alex suggests that they go back to 1957 to find out what they did wrong , Justin denies this , saying they should not solve the problem by doing exactly what caused the problem , however Theresa states that they will have to go back , when she realizes that they left Harper in 1957 . The Russos return to 1957 , where Jerry 's father reveals that he did not sell the restaurant to the landlord , however the restaurant failed to make enough business , and that he has been forced to close it . Justin realizes that when Jerry 's father lost the restaurant , he moved out of the building and since their family no longer lived in the building , the lair disappeared in present day . The Russos decide just to find Harper and go back to present day , and discover that Harper enrolled at Tribeca Prep as soon as they forgot her in 1957 , as Harper did not want to ruin her perfect attendance record . Justin , Alex , and Max go to Tribeca Prep to retrieve Harper , while Jerry and Theresa wait at the sub shop , however Harper decides to stay in the past , as she finds new popularity in 1957 that she does not experience in present day . While at Tribeca , Max introduces the high - five to several students . Alex realizes that if they make the sub shop the 1957 high school hangout , the sub shop will get better business and will not have to close . However , no one has any fun at the sub shop that night as the jukebox is broken . Just as everyone is about to leave , Max plugs his MP3 player into the jukebox and Harper uses her popularity to get the students dancing and having fun at the shop , and the business at the sub shop peaks . The Russos return to the present day , where the lair and the sub shop are back , and Jerry owns the entire building , while the landlord is now the owner of a Janitor service , instead of the building , and the high - five is now called a `` Max '' . Alex then remembers that they forgot Harper back in 1957 and they go back and get her . ( the Russos accidentally end up in 1977 twice in the episode , thanks to Justin ) Guest stars : Brendan Bradley as Hank , Carlo Michael Mancini as Lenny Hune 105 26 `` Harperella '' Victor Gonzalez Richard Goodman & Justin Varava November 18 , 2011 ( 2011 - 11 - 18 ) 427 3.5 The episode begins on Waverly Place where Harper is reading a storybook to a group of children when Alex pushes her away . Alex explains that it 's a Wizard Storybook , a magical storybook that has the power of turning what the person reads real . Then Harper is teleported into the loft where Theresa , her evil ( or `` wicked '' as she referred ) stepmother calls her Harperella ( a combination of Harper and Cinderella ) and forces her to do the chores . Then her evil stepbrothers , Justin and Max come down and give her laundry to her wash . Later Harper is washing the Waverly Substation when Alex appears , as she is Harper 's fairy godmother . Alex explains to Harper that the fairy tale has to run as it 's supposed to before things can go back to the way they were and then vanishes . Then Max comes in and says that the prince charming has decided to use the Substation to be the ballroom for the royal party . Harper says that she can go to the party but her stepfamily laughs at her . Back in the loft Harper summons Alex , she uses a spell to transform Harper 's bookdress into a princess gown and glass bowls into glass slippers . They go down ( through the door ) into the street and Alex turns the hot dog stand into a carriage to take Harper to the party . There she dances with prince charming , Zeke . At the stroke of midnight she goes outside leaving her glass slipper behind . Then , to both girls ' shock , Justin , Max and Zeke ( with pig noses ) rush inside the substation being chased by the big , bad wolf , Mason . Alex realizes that some pages are missing and Cinderella and three little pigs stories were blended together . The pig - turned boys and Harper rush into the loft being chased by Mason . While Alex finds the pages Harper has to keep Mason from eating Zeke ( who built the straw house ) , Alex eventually finds the book pages in a drawer along with other book pages . Alex tries a page from Max 's favourite magic trick book then David Copperfield comes into the room and does some magic tricks which impresses Harper . But another page that Alex tried was from Justin 's science book and a caveman appeared , but the caveman has a thing for Harper . So when Harper is impressed by the magic trick he is jealous and tries to attack David Copperfield . Alex finds the right pages and the story goes back to Cinderella . Zeke Charming comes in and Theresa tries to wear the slipper but fails . Then Harper tries it and fits . She and Zeke go back to the royal party where they dance and then the story ends and the world is returned to its normality . Last but not least , Harper was back in the real world and she lived happily ever after . Finally , Alex planned that Harper and Zeke dance because they were great when they danced in romance , so they practiced but they were really bad . The ball dance is turned into a clogging dance . Special guest stars : David Copperfield as himself , Gregg Sulkin as Mason Guest star : Dan Benson as Zeke Absent : David DeLuise as Jerry Russo 106 27 `` Who Will Be the Family Wizard '' Victor Gonzalez Vince Cheung & Ben Montanio ( Part 1 ) Todd J. Greenwald ( Part 2 ) January 6 , 2012 ( 2012 - 01 - 06 ) 428 -- 429 9.8 During a dinner that Alex made for the family , Professor Crumbs visits to reveal that with this selfless act , the Russo children can finally have their family wizard competition . Round one of the competition is a trivia round , in which questions related to magic are asked . During this round , Harper and Zeke appear . Zeke has accidentally smelled a purple substance in the lair that caused him to turn purple . This causes a griffin to kidnap him and Harper . Alex , Justin and Max use their three time - outs to go and rescue their friends . They make it back , only to discover that they have been gone too long and have been disqualified from the competition . They all return home , where the lair disappears and they all lose their magic , thus becoming mortals . Justin and Max begin to hate Alex because of her insistence on saving Zeke and Harper resulting in them losing . Convinced that the loss of their powers has ruined the family , Jerry decides to sell the sub shop . The kids go for a day without magic , during which , slowly gaining back trust in each other as they reopen and run the shop . Suddenly , they are returned to the area of the Wizard Competition , where the host reveals that the griffin attack ( which was actually meant for Professor Crumbs ) and the weeks they went without magic were tests to test their family bond . They enter the final round of the competition , a massive labyrinth . The first out of the maze will win . Justin makes it out first and is declared the Family Wizard . However , he decides he can not accept this because Alex was about to get out first : Justin had been trapped by magical vines and Alex , near the exit , came back to help . Alex is thus declared the true family wizard . Professor Crumbs , proud of Justin 's integrity in telling the truth , declares that he is going to retire as Headmaster of Wiz - Tech and declares Justin the new headmaster , granting him full wizard powers . Considering Max is the only Russo child that does not get powers or becomes a full wizard , Jerry thus decides to one day pass down the sub shop to Max , which he happily accepts . It ends with the Russo family hugging and gathering together with Alex stating that they are all finally happy at the same time . Special guest stars : Gregg Sulkin as Mason , Bridgit Mendler as Juliet van Heusen Guest stars : Dan Benson as Zeke , Ian Abercrombie as Professor Crumbs , Andy Kindler as Chancellor Tootietootie Note : This is an hour long special .
  Fact 0.0: The Wizards of Waverly Place season 4 episode list gives each episode's number, title, directors, writers, original air date, production code and U.S. viewers in millions.
  Fact 0.1: Episode 80, 'Alex Tells the World', was directed by Victor Gonzalez and written by Gigi McCreery and Perry Rein.
  Fact 0.2: Episode 80 aired November 12, 2010, with production code 401 and 4.1 million U.S. viewers.
  Fact 0.3: In 'Alex Tells the World', the Russos and Mason make it back home but their wizard powers are still gone.
  Fact 0.4: In 'Alex Tells the World', Alex reveals to reporters that they are wizards and that a group of wizards is held captive by the government.
  Fact 0.5: In 'Alex Tells the World', Professor Crumbs tells Alex that everything was a test she failed and orders her to Wizard Court for exposing wizardry.
  Fact 0.6: In 'Alex Tells the World', Justin is ordered to Wizard Court because he exposed magic to Agent Lamwood.
  Fact 0.7: Agent Lamwood was a creation from Professor Crumbs' mind.
  Fact 0.8: In 'Alex Tells the World', the judges rule Alex and Justin guilty.
  Fact 0.9: In 'Alex Tells the World', Professor Crumbs demotes Alex and Justin to level one in the Family Wizard Competition, behind Max by two levels.
  Fact 0.10: In 'Alex Tells the World', Max sets traps in the Sub Station for the government but falls for one of them.
  Fact 0.11: Gregg Sulkin plays Mason as a special guest star in 'Alex Tells the World'.
  Fact 0.12: Ian Abercrombie guest stars as Professor Crumbs in 'Alex Tells the World'.
  Fact 0.13: Episode 81, 'Alex Gives Up', was directed by Victor Gonzalez and written by Todd J. Greenwald, and aired November 27, 2010 with production code 402.
  Fact 0.14: In 'Alex Gives Up', Alex decides to give up the wizard competition to spend more time with Mason.
  Fact 0.15: In 'Alex Gives Up', Alex thinks giving up does not matter since Max is all the way in the lead.
  Fact 0.16: In 'Alex Gives Up', Chancellor Tootietootie tells Alex that non-wizards and werewolves cannot date.
  Fact 0.17: In 'Alex Gives Up', Max's picture on the front of Future Wizards magazine attracts the daughter of a family of Cucuys.
  Fact 0.18: Cucuys are mythical Latino monsters.
  Fact 0.19: In 'Alex Gives Up', the Cucuys invite Max to a dinner party on their yacht.
  Fact 0.20: In 'Alex Gives Up', Alex plans to invite Chancellor Tootietootie to the Cucuy party to get him to appeal the law against werewolves and mortals dating.
  Fact 0.21: In 'Alex Gives Up', Lisa Cucuy finds out Mason is a werewolf and decides she wants him instead of Max.
  Fact 0.22: In 'Alex Gives Up', Alex gets jealous when Lisa flirts with Mason.
  Fact 0.23: In 'Alex Gives Up', Alex says embarrassing things about Mason to everyone on the yacht so he will get mad enough to turn into a werewolf.
  Fact 0.24: In 'Alex Gives Up', Carlos and Julie Cucuy jump off the boat because Cucuys are scared of werewolves.
  Fact 0.25: In 'Alex Gives Up', Jerry jumps off the boat after Carlos and Julie.
  Fact 0.26: In 'Alex Gives Up', Alex tells Lisa she can get off the boat the easy way or her way.
  Fact 0.27: In 'Alex Gives Up', Lisa jumps off the boat.
  Fact 0.28: In 'Alex Gives Up', Chancellor Tootietootie says the case will not be appealed because Mason turning into a werewolf proved the point that they are dangerous.
  Fact 0.29: In 'Alex Gives Up', Alex and Mason have to break up to be friends.
  Fact 0.30: In 'Alex Gives Up', Harper finishes writing her first novel based on the werewolf-wizard relationship.
  Fact 0.31: In 'Alex Gives Up', Jerry accidentally grabs Harper's just-finished novel while trying to get out of the water, causing him to fall back in.
  Fact 0.32: In 'Alex Gives Up', Justin tutors a class of delinquent wizards to gain a level to re-enter the Wizard Competition.
  Fact 0.33: Gregg Sulkin plays Mason as a special guest star in 'Alex Gives Up'.
  Fact 0.34: Andy Kindler guest stars as Chancellor Tootietootie in 'Alex Gives Up'.
  Fact 0.35: Frank Pacheco guest stars as Felix in 'Alex Gives Up'.
  Fact 0.36: David Barrera guest stars as Carlos Cucuy in 'Alex Gives Up'.
  Fact 0.37: Roxana Brusso guest stars as Julie Cucuy in 'Alex Gives Up'.
  Fact 0.38: Samantha Boscarino guest stars as Lisa Cucuy in 'Alex Gives Up'.
  Fact 0.39: Kari Wahlgren guest stars as Helen in 'Alex Gives Up'.
  Fact 0.40: Episode 82, 'Lucky Charmed', was directed by Victor Gonzalez and written by Justin Varava, and aired December 10, 2010 with production code 403 and 3.0 million U.S. viewers.
  Fact 0.41: In 'Lucky Charmed', Harper tries teaching Alex how to live without magic.
  Fact 0.42: In 'Lucky Charmed', Alex gets in big trouble for crashing Mr. Laritate's car, causing a disagreement with Harper.
  Fact 0.43: As punishment in 'Lucky Charmed', Alex has to clean the school's garbage cans.
  Fact 0.44: In 'Lucky Charmed', Mr. Laritate forgives Alex after seeing how the crash influenced her.
  Fact 0.45: In 'Lucky Charmed', Alex realizes she will be okay without magic.
  Fact 0.46: In 'Lucky Charmed', Alex uses Mr. Laritate's lucky life-saving hula girl figurine, Leilani, for luck.
  Fact 0.47: In 'Lucky Charmed', Alex turns into the hula girl and guides Harper through her driving test.
  Fact 0.48: In 'Lucky Charmed', Harper passes her driving test.
  Fact 0.49: In 'Lucky Charmed', Jerry wants to pass the wizard family robe to Max, but Justin has a hard time letting go of it.
  Fact 0.50: Bill Chott guest stars as Mr. Laritate in 'Lucky Charmed'.
  Fact 0.51: Julio Oscar Mechoso guest stars as DMV Instructor in 'Lucky Charmed'.
  Fact 0.52: Maria Canals Barrera, who plays Theresa Russo, was absent from 'Lucky Charmed'.
  Fact 0.53: Episode 83, 'Journey to the Center of Mason', was directed by Robbie Countryman and written by Peter Dirksen, and aired December 17, 2010 with production code 404.
  Fact 0.54: In 'Journey to the Center of Mason', Alex can no longer date Mason after finding out she will lose her powers.
  Fact 0.55: In 'Journey to the Center of Mason', Alex and Mason decide to try being best friends instead.
  Fact 0.56: In 'Journey to the Center of Mason', Dean, Alex's ex-boyfriend, asks Alex to get back together with him.
  Fact 0.57: In 'Journey to the Center of Mason', Mason gets jealous of Dean.
  Fact 0.58: In 'Journey to the Center of Mason', Max tells Mason that Dean and Alex used to date.
  Fact 0.59: In 'Journey to the Center of Mason', Mason turns into a werewolf and eats Dean.
  Fact 0.60: In 'Journey to the Center of Mason', Alex, Justin and Max turn Justin's toy Captain Jim Bob submarine big and go in it.
  Fact 0.61: In 'Journey to the Center of Mason', Alex, Justin and Max shrink the submarine and go into Mason's mouth.
  Fact 0.62: Inside Mason, Alex, Max and Justin see Mason's thoughts, which are all of Alex.
  Fact 0.63: In 'Journey to the Center of Mason', Alex, Max and Justin get Dean out.
  Fact 0.64: In 'Journey to the Center of Mason', Alex tells Dean he was knocked out and the doctor's solution was for them all to dress up as cows.
  Fact 0.65: In 'Journey to the Center of Mason', Dean offers again to get back together with Alex, and she says no.
  Fact 0.66: In 'Journey to the Center of Mason', Alex gets back together with Mason.
  Fact 0.67: Gregg Sulkin plays Mason as a special guest star in 'Journey to the Center of Mason'.
  Fact 0.68: Daniel Samonas guest stars as Dean in 'Journey to the Center of Mason'.
  Fact 0.69: Frank Pacheco guest stars as Felix in 'Journey to the Center of Mason'.
  Fact 0.70: Shoshana Bush guest stars as Tyler in 'Journey to the Center of Mason'.
  Fact 0.71: Episode 84, 'Three Maxes and a Little Lady', was directed by Victor Gonzalez and written by Richard Goodman, and aired January 7, 2011 with production code 405 and 4.0 million U.S. viewers.
  Fact 0.72: In 'Three Maxes and a Little Lady', Alex joins Justin's wizard class to try to move up in the competition.
  Fact 0.73: In 'Three Maxes and a Little Lady', Max joins a sophisticated wizard society.
  Fact 0.74: In 'Three Maxes and a Little Lady', the society suggests Max move the wizard competition up to a few days away.
  Fact 0.75: In 'Three Maxes and a Little Lady', Max quits the society because he finds out they are taking advantage of him.
  Fact 0.76: In 'Three Maxes and a Little Lady', Alex and Justin transform into Max to change the date of the family wizard competition back to its original date, and succeed.
  Fact 0.77: At the end of 'Three Maxes and a Little Lady', Alex and Justin accidentally turn Max indefinitely into a little girl.
  Fact 0.78: Bailee Madison guest stars as Maxine in 'Three Maxes and a Little Lady'.
  Fact 0.79: Frank Pacheco guest stars as Felix in 'Three Maxes and a Little Lady'.
  Fact 0.80: Kari Wahlgren guest stars as Helen in 'Three Maxes and a Little Lady'.
  Fact 0.81: Shane Harper guest stars as Fidel in 'Three Maxes and a Little Lady'.
  Fact 0.82: Bailee Madison begins her recurring role as Maxine, the female Max, in 'Three Maxes and a Little Lady'.
  Fact 0.83: Jake T. Austin was absent in four other episodes and returns at the end of the tenth episode, 'Back to Max'.
  Fact 0.84: Episode 85, 'Daddy's Little Girl', was directed by Robbie Countryman and written by Gigi McCreery and Perry Rein, and aired January 21, 2011 with production code 406 and 3.4 million U.S. viewers.
  Fact 0.85: In 'Daddy's Little Girl', the parents pay more attention to Max, who is now Maxine, and Alex becomes jealous.
  Fact 0.86: In 'Daddy's Little Girl', Justin takes Maxine to her karate class, where Maxine kicks Justin's butt.
  Fact 0.87: In 'Daddy's Little Girl', Alex makes Jerry's favorite sandwich to win his love back.
  Fact 0.88: In 'Daddy's Little Girl', Maxine announces she beat Justin in karate, and Jerry falls for her cuteness again.
  Fact 0.89: In 'Daddy's Little Girl', Alex and Justin cast spells on Maxine to change her back, which only makes her cuter and furious.
  Fact 0.90: In 'Daddy's Little Girl', Maxine demands she kicks either Alex's or Justin's butt.
  Fact 0.91: In 'Daddy's Little Girl', Alex casts a spell on Justin to make him a karate master.
  Fact 0.92: In 'Daddy's Little Girl', Justin beats Maxine, and Maxine is hurt physically.
  Fact 0.93: In 'Daddy's Little Girl', Jerry and Theresa rush to Maxine's side.
  Fact 0.94: In 'Daddy's Little Girl', Justin leaves, and Alex leaves after him, heartbroken.
  Fact 0.95: In 'Daddy's Little Girl', Jerry tells Alex he fell for Maxine because she reminded him of Alex when she was little.
  Fact 0.96: In 'Daddy's Little Girl', Zeke thinks the Russos hate him, but it was really Harper's alibi to keep him away from the Sub Station.
  Fact 0.97: Bailee Madison guest stars as Maxine in 'Daddy's Little Girl'.
  Fact 0.98: Dan Benson guest stars as Zeke in 'Daddy's Little Girl'.
  Fact 0.99: Lanny Joon guest stars as Sensei in 'Daddy's Little Girl'.
  Fact 0.100: Jake T. Austin, who plays Max, was absent from 'Daddy's Little Girl'.
  Fact 0.101: Episode 86, 'Everything's Rosie for Justin', was directed by Victor Gonzalez and written by Justin Varava, and aired February 4, 2011 with production code 407 and 3.9 million U.S. viewers.
  Fact 0.102: In 'Everything's Rosie for Justin', Justin and his delinquent class have a wizard wand dance assessment to get them back in Wiztech.
  Fact 0.103: In 'Everything's Rosie for Justin', Rosie, a new student, is an angel.
  Fact 0.104: In 'Everything's Rosie for Justin', Justin falls madly in love with Rosie.
  Fact 0.105: In 'Everything's Rosie for Justin', Harper makes cards that customers get hole punched each time they buy a sandwich, and nine punches earn a free sandwich.
  Fact 0.106: In 'Everything's Rosie for Justin', one man punches his own card, demands a free sandwich, and brings dozens of people with pre-punched cards.
  Fact 0.107: In 'Everything's Rosie for Justin', Maxine uses her cuteness to convince customers not to exploit her parents.
  Fact 0.108: In 'Everything's Rosie for Justin', Justin kicks Rosie out of his class so it does not fail the assessment.
  Fact 0.109: In 'Everything's Rosie for Justin', Alex gets Rosie to rejoin the class and puts a copycat spell on her.
  Fact 0.110: In 'Everything's Rosie for Justin', a squirrel-frog attaches itself to Alex's foot during the assessment.
  Fact 0.111: In 'Everything's Rosie for Justin', Rosie reveals herself to be an angel during the assessment.
  Fact 0.112: In 'Everything's Rosie for Justin', the class fails the assessment.
  Fact 0.113: In 'Everything's Rosie for Justin', Justin starts dating Rosie.
  Fact 0.114: Bailee Madison guest stars as Maxine in 'Everything's Rosie for Justin'.
  Fact 0.115: Frank Pacheco guest stars as Felix in 'Everything's Rosie for Justin'.
  Fact 0.116: Leven Rambin guest stars as Rosie in 'Everything's Rosie for Justin'.
  Fact 0.117: Diane Delano guest stars as Penny in 'Everything's Rosie for Justin'.
  Fact 0.118: Chris Coppola guest stars as Customer in 'Everything's Rosie for Justin'.
  Fact 0.119: Cameron Sanders guest stars as Nelvis in 'Everything's Rosie for Justin'.
  Fact 0.120: Jake T. Austin, who plays Max, was absent from 'Everything's Rosie for Justin'.
  Fact 0.121: Episode 87, 'Dancing with Angels', was directed by Victor Gonzalez and written by Richard Goodman, and aired February 11, 2011 with production code 408 and 4.5 million U.S. viewers.
  Fact 0.122: In 'Dancing with Angels', Justin and Rosie start dating, but their date gets ruined, so they want a second date.
  Fact 0.123: In 'Dancing with Angels', Alex suggests an Angel Club in Los Angeles, but Rosie says only Angels are allowed.
  Fact 0.124: In 'Dancing with Angels', Maxine will not tell their parents as long as Alex brings her back an Ozzy Osbourne stone.
  Fact 0.125: In 'Dancing with Angels', Justin, Harper and Alex sneak into the Angel Club with Rosie.
  Fact 0.126: In 'Dancing with Angels', Zeedrik asks if they are angels, and they say they are.
  Fact 0.127: In 'Dancing with Angels', Theresa and Jerry force Maxine to join a pageant so she will tell them where the others are.
  Fact 0.128: In 'Dancing with Angels', Alex and Harper cannot fly, so Justin secretly uses his wand to give Harper flying powers.
  Fact 0.129: In 'Dancing with Angels', Zeedrik tests them by having them sing while playing the harp, and they fail.
  Fact 0.130: In 'Dancing with Angels', Alex, Justin and Harper are accepted as angels until the key-chain of Ozzy Osbourne's star reverts to normal.
  Fact 0.131: In 'Dancing with Angels', Zeedrik believes they are really angels of darkness, and everyone in the club runs off, even Rosie.
  Fact 0.132: In 'Dancing with Angels', Rosie comes back to comfort Justin, and her wings are shown to be black.
  Fact 0.133: In 'Dancing with Angels', Justin does not see Rosie's black wings because he is looking forward.
  Fact 0.134: In 'Dancing with Angels', Maxine wins the beauty pageant, and Jerry and Theresa celebrate.
  Fact 0.135: Bailee Madison guest stars as Maxine in 'Dancing with Angels'.
  Fact 0.136: Leven Rambin guest stars as Rosie in 'Dancing with Angels'.
  Fact 0.137: Ransford Doherty guest stars as Zeedrik in 'Dancing with Angels'.
  Fact 0.138: Jake T. Austin, who plays Max, was absent from 'Dancing with Angels'.
  Fact 0.139: Episode 88, 'Wizards vs. Angels', was a one-hour special directed by Victor Gonzalez and written by Vince Cheung and Ben Montanio, and aired February 18, 2011 with production codes 409 and 410 and 5.1 million U.S. viewers.
  Fact 0.140: In 'Wizards vs. Angels', Rosie is an Angel of Darkness and has been tricking Justin to make him evil.
  Fact 0.141: In 'Wizards vs. Angels', Alex finds out Rosie is an Angel of Darkness with the help of Tina, a guardian angel in training.
  Fact 0.142: In 'Wizards vs. Angels', Justin crosses over to the dark side with Rosie.
  Fact 0.143: In 'Wizards vs. Angels', Justin steals the moral compass and gives it to Gorog so Gorog can turn it from good to bad.
  Fact 0.144: In 'Wizards vs. Angels', Rosie tries to get Justin to run away because Gorog wants to destroy him.
  Fact 0.145: In 'Wizards vs. Angels', Justin refuses to leave and breaks his wand in halves.
  Fact 0.146: In 'Wizards vs. Angels', Alex tries to convince Justin that he is a good wizard.
  Fact 0.147: In 'Wizards vs. Angels', Maxine is enrolled in Tribeca Prep as part of a cousin exchange program.
  Fact 0.148: In 'Wizards vs. Angels', Harper insists Maxine have a slumber party, which becomes a disaster.
  Fact 0.149: In 'Wizards vs. Angels', Tina reveals that Rosie was a good angel, and Gorog corrupted her before her transport arrived.
  Fact 0.150: In 'Wizards vs. Angels', Alex and Tina go to the Dark Realm to save Justin.
  Fact 0.151: In 'Wizards vs. Angels', Alex borrows a pair of wings from the guardian angels.
  Fact 0.152: In 'Wizards vs. Angels', Alex takes the Moral Compass and tries to turn it to good, but Justin stops her.
  Fact 0.153: In 'Wizards vs. Angels', Rosie uses her good angel side, and they fly up.
  Fact 0.154: In 'Wizards vs. Angels', Justin turns the compass to good when they land.
  Fact 0.155: In 'Wizards vs. Angels', Tina and Alex take the compass and run.
  Fact 0.156: In 'Wizards vs. Angels', when Rosie and Justin kiss, Rosie turns into a good angel with white wings.
  Fact 0.157: In 'Wizards vs. Angels', Justin loses his dark wings.
  Fact 0.158: Bill Chott guest stars as Mr. Laritate in 'Wizards vs. Angels'.
  Fact 0.159: Bailee Madison guest stars as Maxine in 'Wizards vs. Angels'.
  Fact 0.160: Leven Rambin guest stars as Rosie in 'Wizards vs. Angels'.
  Fact 0.161: John Rubinstein guest stars as Gorog in 'Wizards vs. Angels'.
  Fact 0.162: China McClain guest stars as Tina in 'Wizards vs. Angels'.
  Fact 0.163: Amy Tolsky guest stars as Florence in 'Wizards vs. Angels'.
  Fact 0.164: Jake T. Austin, who plays Max, was absent from 'Wizards vs. Angels'.
  Fact 0.165: Episode 89, 'Back To Max', was directed by Guy Distad and written by Todd J. Greenwald, and aired March 11, 2011 with production code 411 and 3.7 million U.S. viewers.
  Fact 0.166: In 'Back To Max', Justin invites Professor Crumbs to check on his delinquent wizards class.
  Fact 0.167: In 'Back To Max', Maxine interrupts, and Alex and Justin try to find a way to turn Maxine back to Max.
  Fact 0.168: In 'Back To Max', Harper takes a role in the school's Spirit of America play, but is replaced by Maxine.
  Fact 0.169: Jake T. Austin returns as Max near the end of 'Back To Max'.
  Fact 0.170: Bailee Madison marks her final appearance as Maxine in 'Back To Max'.
  Fact 0.171: Bill Chott guest stars as Mr. Laritate in 'Back To Max'.
  Fact 0.172: Ian Abercrombie guest stars as Professor Crumbs in 'Back To Max'.
  Fact 0.173: Bailee Madison guest stars as Maxine in 'Back To Max'.
  Fact 0.174: Cameron Sanders guest stars as Nelvis in 'Back To Max'.
  Fact 0.175: LJ Benet guest stars as Little Crumbs in 'Back To Max'.
  Fact 0.176: Jackie Evancho guest stars as Choir Girl in 'Back To Max'.
  Fact 0.177: Episode 90, 'Zeke Finds Out', was directed by David DeLuise and written by Peter Dirksen, and aired April 8, 2011 with production code 412 and 3.0 million U.S. viewers.
  Fact 0.178: In 'Zeke Finds Out', Alex uses magic to make Zeke's tricks come true after she gets bored of his failing magic tricks.
  Fact 0.179: In 'Zeke Finds Out', Zeke tells Harper he believes he is a wizard and books a magic act at the sub station for a kid's birthday party.
  Fact 0.180: In 'Zeke Finds Out', Justin and Harper decide to leave everything up to Alex.
  Fact 0.181: In 'Zeke Finds Out', Harper tells Alex to tell Zeke the truth about wizards.
  Fact 0.182: In 'Zeke Finds Out', Alex is reluctant to expose wizardry because it could get her kicked out of the wizard competition forever.
  Fact 0.183: In 'Zeke Finds Out', Zeke breaks up with Harper after finding out she is keeping a secret from him.
  Fact 0.184: In 'Zeke Finds Out', Alex makes Harper disappear before she can expose wizardry to Zeke.
  Fact 0.185: In 'Zeke Finds Out', Justin freezes everyone except himself and Zeke.
  Fact 0.186: In 'Zeke Finds Out', Justin tells Zeke that he is a wizard and flashes him into their lair to unveil the secret.
  Fact 0.187: In 'Zeke Finds Out', Zeke promises he will never tell anyone about wizards.
  Fact 0.188: In 'Zeke Finds Out', Zeke and Harper reconcile, and Alex and Harper apologize and make up.
  Fact 0.189: Dan Benson guest stars as Zeke in 'Zeke Finds Out'.
  Fact 0.190: Maurice G. Smith guest stars as Big Mitch in 'Zeke Finds Out'.
  Fact 0.191: Maria Canals Barrera, who plays Theresa Russo, was absent from 'Zeke Finds Out'.
  Fact 0.192: David DeLuise, who plays Jerry Russo, was absent from 'Zeke Finds Out'.
  Fact 0.193: Episode 91, 'Magic Unmasked', was directed by David DeLuise and written by Justin Varava, and aired May 13, 2011 with production code 413 and 2.7 million U.S. viewers.
  Fact 0.194: In 'Magic Unmasked', a former legendary Luchador named Muy Macho visits the Sub Station.
  Fact 0.195: In 'Magic Unmasked', Alex finds out she was the reason Muy Macho quit lucha libre.
  Fact 0.196: In 'Magic Unmasked', Alex arranges a lucha libre match with Muy Macho and Jerry to restore his honor.
  Fact 0.197: In 'Magic Unmasked', Zeke asks too many questions about wizardry.
  Fact 0.198: In 'Magic Unmasked', Justin offers Zeke one magical wish if he promises to stop questioning him about magic.
  Fact 0.199: In 'Magic Unmasked', Zeke's wish is to defeat Muy Macho in the match.
  Fact 0.200: In 'Magic Unmasked', Max pretends to like Talia's hobbies but does not enjoy them.
  Fact 0.201: Dan Benson guest stars as Zeke in 'Magic Unmasked'.
  Fact 0.202: Valente Rodriguez guest stars as Muy Macho in 'Magic Unmasked'.
  Fact 0.203: McKaley Miller guest stars as Talia in 'Magic Unmasked'.
  Fact 0.204: Episode 92, 'Meet the Werewolves', was directed by Victor Gonzalez and written by David Henrie, and aired June 17, 2011 with production code 415 and 4.0 million U.S. viewers.
  Fact 0.205: In 'Meet the Werewolves', Alex asks to meet Mason's parents, and Mason shows her fake parents.
  Fact 0.206: In 'Meet the Werewolves', Mason takes Alex to the Autumn Moon Feast, a werewolf holiday, to meet his real parents.
  Fact 0.207: In 'Meet the Werewolves', Alex uses a spell to change herself and Harper into werewolves.
  Fact 0.208: In 'Meet the Werewolves', Alex tries to be the worst werewolf possible in front of Mason's parents.
  Fact 0.209: In 'Meet the Werewolves', Mason's parents like Alex as a werewolf.
  Fact 0.210: In 'Meet the Werewolves', Mason tells his parents that he truly loves Alex and that she is a wizard.
  Fact 0.211: In 'Meet the Werewolves', Alex changes back to a wizard and Mason turns back to human form.
  Fact 0.212: In 'Meet the Werewolves', Mason's parents try to eat Alex and Mason, and they make a near escape.
  Fact 0.213: In 'Meet the Werewolves', Max makes his parents' food taste like kid food.
  Fact 0.214: In 'Meet the Werewolves', Jerry and Theresa act like little kids after eating the food.
  Fact 0.215: In 'Meet the Werewolves', Justin uses a spell on a pizza to turn Jerry and Theresa back to their regular selves.
  Fact 0.216: In 'Meet the Werewolves', Max uses a spell on cookies to make them older, and they turn into teenagers.
  Fact 0.217: Gregg Sulkin plays Mason as a special guest star in 'Meet the Werewolves'.
  Fact 0.218: Harry Van Gorkum guest stars as Grant Greybeck in 'Meet the Werewolves'.
  Fact 0.219: Robin Riker guest stars as Linda Greybeck in 'Meet the Werewolves'.
  Fact 0.220: Marianne Muellerleile guest stars as Molly in 'Meet the Werewolves'.
  Fact 0.221: Eric Zuckerman guest stars as Bill in 'Meet the Werewolves'.
  Fact 0.222: Episode 93, 'Beast Tamer', was directed by Victor Gonzalez and written by Gigi McCreery and Perry Rein, and aired June 24, 2011 with production code 416 and 4.0 million U.S. viewers.
  Fact 0.223: In 'Beast Tamer', Alex, Justin and Max win four tickets to the Beast Bowl.
  Fact 0.224: In 'Beast Tamer', Beast Tamer Chase Riprock delivers the tickets, flirts with Alex, and invites the group on a pre-bowl tour.
  Fact 0.225: In 'Beast Tamer', Alex invites Mason to go with them, but he says he cannot.
  Fact 0.226: In 'Beast Tamer', Justin tries to tame the beast so Max can have his photo taken with it, and both are caught and banned from the event.
  Fact 0.227: In 'Beast Tamer', Chase tries to kiss Alex, but she rejects him and returns to the mortal world.
  Fact 0.228: In 'Beast Tamer', Alex finds Mason coming out of a hardware store, where he is evasive about his plans.
  Fact 0.229: In 'Beast Tamer', Mason is making an anniversary present for Alex, which is a sculpture of himself and Alex.
  Fact 0.230: In 'Beast Tamer', Harper tells Mason that Chase likes Alex and urges him to surprise her with the gift at the Beast Bowl.
  Fact 0.231: In 'Beast Tamer', Justin and Max return to the Beast Bowl disguised as beast taming clowns.
  Fact 0.232: In 'Beast Tamer', the beast escapes and snatches Alex, and Alex throws the whip to Chase.
  Fact 0.233: In 'Beast Tamer', Chase tames the beast, which drops Alex.
  Fact 0.234: In 'Beast Tamer', Mason reveals his gift to Alex.
  Fact 0.235: In 'Beast Tamer', Alex and Mason leave together with the sculpture.
  Fact 0.236: Gregg Sulkin plays Mason as a special guest star in 'Beast Tamer'.
  Fact 0.237: Nick Roux guest stars as Chase in 'Beast Tamer'.
  Fact 0.238: Maria Canals Barrera, who plays Theresa Russo, was absent from 'Beast Tamer'.
  Fact 0.239: David DeLuise, who plays Jerry Russo, was absent from 'Beast Tamer'.
  Fact 0.240: Episode 94, 'Wizard of the Year', was directed by Victor Gonzalez and written by Richard Goodman, and aired July 8, 2011 with production code 417 and 3.6 million U.S. viewers.
  Fact 0.241: In 'Wizard of the Year', Alex is crowned Wizard of the Year for saving the world from dark angels.
  Fact 0.242: In 'Wizard of the Year', Alex is reinstated in the Wizard Competition.
  Fact 0.243: In 'Wizard of the Year', a banquet honors Alex's achievement.
  Fact 0.244: In 'Wizard of the Year', Chase Riprock visits the lair to congratulate Alex.
  Fact 0.245: In 'Wizard of the Year', Keith Keith hounds them about being in a romantic relationship, and Alex says she already has a boyfriend.
  Fact 0.246: In 'Wizard of the Year', Keith Keith confirms that Chase and Alex are dating.
  Fact 0.247: In 'Wizard of the Year', Justin's video only contains him complaining about Alex.
  Fact 0.248: In 'Wizard of the Year', Mason stands Alex up on the night of the awards banquet.
  Fact 0.249: In 'Wizard of the Year', Chancellor TootieTootie tells Justin his display of affection and pride for Alex may reinstate him into the competition.
  Fact 0.250: In 'Wizard of the Year', Justin tries to destroy the tape.
  Fact 0.251: In 'Wizard of the Year', Chase sits at the Russos' table at the banquet.
  Fact 0.252: In 'Wizard of the Year', Mason sees Alex and Chase flirting and a short battle between Mason and Chase ensues.
  Fact 0.253: In 'Wizard of the Year', Alex breaks up the fight and chooses neither Mason nor Chase.
  Fact 0.254: In 'Wizard of the Year', Alex breaks up with Mason.
  Fact 0.255: Gregg Sulkin plays Mason as a special guest star in 'Wizard of the Year'.
  Fact 0.256: Andy Kindler guest stars as Chancellor Tootietootie in 'Wizard of the Year'.
  Fact 0.257: Nick Roux guest stars as Chase in 'Wizard of the Year'.
  Fact 0.258: Justin Guarini guest stars as Keith Keith in 'Wizard of the Year'.
  Fact 0.259: Episode 95, 'Misfortune at the Beach', was directed by Jody Margolin Hahn and written by Vince Cheung and Ben Montanio, and aired July 24, 2011 with production code 420 and 3.5 million U.S. viewers.
  Fact 0.260: In 'Misfortune at the Beach', the Russos go to the beach on an extremely hot day.
  Fact 0.261: In 'Misfortune at the Beach', the Russos come across Zelzar, a fortune-telling machine.
  Fact 0.262: In 'Misfortune at the Beach', Jerry warns the kids that Zelzar is from the wizard world and a wizard's fortune really comes true.
  Fact 0.263: In 'Misfortune at the Beach', Alex gets a fortune that says 'Say good-bye to your life.'
  Fact 0.264: In 'Misfortune at the Beach', Alex comes close to life-threatening situations multiple times.
  Fact 0.265: In 'Misfortune at the Beach', Alex, Justin, Max and Harper make a compromise with Zelzar: if they extract him from the machine and let him enjoy a day at the beach, he will take back Alex's fortune.
  Fact 0.266: In 'Misfortune at the Beach', Zelzar reveals he cannot take away Alex's fortune but can give it to the next person.
  Fact 0.267: In 'Misfortune at the Beach', a little girl gets Alex's fortune.
  Fact 0.268: In 'Misfortune at the Beach', a man from Random Prize Giveaway says 'Say good-bye to your life because we're randomly giving you one million dollars!'
  Fact 0.269: Michael Carbonaro guest stars as Zelzar in 'Misfortune at the Beach'.
  Fact 0.270: John J. York guest stars as Game Show Host in 'Misfortune at the Beach'.
  Fact 0.271: Episode 96, 'Wizards vs. Asteroid', was directed by Victor Gonzalez and written by Peter Dirksen, and aired August 19, 2011 with production code 418 and 3.6 million U.S. viewers.
  Fact 0.272: In 'Wizards vs. Asteroid', a huge asteroid is hurtling towards the earth.
  Fact 0.273: In 'Wizards vs. Asteroid', the Russos decide to hide in the wizard world, but Alex, Justin and Max go into space to destroy the asteroid.
  Fact 0.274: In 'Wizards vs. Asteroid', Alex finds out she is not graduating high school.
  Fact 0.275: In 'Wizards vs. Asteroid', a small part of the asteroid hits the school, giving Alex a chance to graduate.
  Fact 0.276: Dan Benson guest stars as Zeke in 'Wizards vs. Asteroid'.
  Fact 0.277: Bill Chott guest stars as Mr. Laritate in 'Wizards vs. Asteroid'.
  Fact 0.278: Kristina Hayes guest stars as Reporter in 'Wizards vs. Asteroid'.
  Fact 0.279: Episode 97, 'Justin's Back In', was directed by Guy Distad and written by Todd J. Greenwald, and aired August 26, 2011 with production code 419 and 3.2 million U.S. viewers.
  Fact 0.280: In 'Justin's Back In', Justin's class of delinquent wizards has completed their studies and can rejoin WizTech if they all pass their final evaluation.
  Fact 0.281: In 'Justin's Back In', all of the students fail the final evaluation, which Alex suspects is wrong.
  Fact 0.282: In 'Justin's Back In', the class had actually passed, but the historian who checked the exams was evil and lied about the scores.
  Fact 0.283: In 'Justin's Back In', the evil historian attacks Justin's class, and Justin stops him and saves Alex.
  Fact 0.284: In 'Justin's Back In', a student stops the historian by pulling the most powerful wand in the wizard world out of a crystal ball.
  Fact 0.285: In 'Justin's Back In', the student is a descendant of a famous wizard who was previously thought to have no living descendants.
  Fact 0.286: In 'Justin's Back In', Justin's class is readmitted into WizTech, and Justin is officially back in the family wizard competition.
  Fact 0.287: In 'Justin's Back In', Jerry and Theresa try to recreate Max's childhood accomplishments with the help of Harper.
  Fact 0.288: In 'Justin's Back In', during the credits it is revealed that Max had kept his favorite memories all along.
  Fact 0.289: Tim Conway guest stars as Cragmont, as special guest star, in 'Justin's Back In'.
  Fact 0.290: Ian Abercrombie guest stars as Professor Crumbs in 'Justin's Back In'.
  Fact 0.291: Frank Pacheco guest stars as Felix in 'Justin's Back In'.
  Fact 0.292: Cameron Sanders guest stars as Nelvis in 'Justin's Back In'.
  Fact 0.293: Episode 98, 'Alex the Puppetmaster', was directed by Victor Gonzalez and written by Gigi McCreery and Perry Rein, and aired September 16, 2011 with production code 421 and 3.0 million U.S. viewers.
  Fact 0.294: In 'Alex the Puppetmaster', Alex and Harper decide to do a puppet show to raise money for a new apartment, and Zeke and Justin help them.
  Fact 0.295: In 'Alex the Puppetmaster', Alex forgets to write the lines for the show.
  Fact 0.296: In 'Alex the Puppetmaster', Harper gets mad and does a show of her own, with puppets that act like the way Alex treats her.
  Fact 0.297: In 'Alex the Puppetmaster', Alex makes Justin and Zeke puppets for her show and steals Harper's crowd.
  Fact 0.298: In 'Alex the Puppetmaster', Alex apologizes to Harper using the puppets.
  Fact 0.299: In 'Alex the Puppetmaster', Talia's parents meet Theresa and Jerry for the first time, and it does not go well.
  Fact 0.300: In 'Alex the Puppetmaster', Justin puts a spell on Talia's parents to forget they ever met Theresa and Jerry.
  Fact 0.301: In 'Alex the Puppetmaster', Talia's parents meet Theresa and Jerry again and end up watching a 16-hour play together.
  Fact 0.302: Joely Fisher guest stars as Meg Robinson, as special guest star, in 'Alex the Puppetmaster'.
  Fact 0.303: Dan Benson guest stars as Zeke in 'Alex the Puppetmaster'.
  Fact 0.304: James Urbaniak guest stars as Rob Robinson in 'Alex the Puppetmaster'.
  Fact 0.305: McKaley Miller guest stars as Talia in 'Alex the Puppetmaster'.
  Fact 0.306: Episode 99, 'My Two Harpers', was directed by Victor Gonzalez and written by Manny Basanese, and aired September 30, 2011 with production code 422 and 3.0 million U.S. viewers.
  Fact 0.307: In 'My Two Harpers', Harper and Zeke spend so much time together that Alex decides to make a Harper clone.
  Fact 0.308: In 'My Two Harpers', Justin comes up with ideas to save money in the sub-shop.
  Fact 0.309: In 'My Two Harpers', Max starts a fast-food restaurant in the wizard world.
  Fact 0.310: Dan Benson guest stars as Zeke in 'My Two Harpers'.
  Fact 0.311: Maria Canals Barrera, who plays Theresa Russo, was absent from 'My Two Harpers'.
  Fact 0.312: Episode 100, 'Wizards of Apartment 13B', was directed by Guy Distad and written by Justin Varava, and aired October 7, 2011 with production code 423 and 3.5 million U.S. viewers.
  Fact 0.313: In 'Wizards of Apartment 13B', Alex and Harper receive a flyer for a hotel.
  Fact 0.314: In 'Wizards of Apartment 13B', the hotel's owner, Dexter, sells them Apartment 13B, which belongs to a floor for non-humans.
  Fact 0.315: In 'Wizards of Apartment 13B', Harper is forced to use a training wand that can only open things.
  Fact 0.316: In 'Wizards of Apartment 13B', Mason lives on the floor and will not stop trying to win Alex back.
  Fact 0.317: In 'Wizards of Apartment 13B', Alex and Harper throw a party that the whole floor attends, including Felix.
  Fact 0.318: In 'Wizards of Apartment 13B', Mason uses Harper's wand to open Alex's heart, but she flirts with an ugly giant.
  Fact 0.319: In 'Wizards of Apartment 13B', Mason makes Alex open her heart to Felix.
  Fact 0.320: In 'Wizards of Apartment 13B', Theresa and Jerry trick Justin into going to Alex's apartment.
  Fact 0.321: In 'Wizards of Apartment 13B', Justin fixes Mason's mistakes by resetting Harper's wand, and it is revealed that he misses Alex.
  Fact 0.322: In 'Wizards of Apartment 13B', Alex, freed from Mason's spell, is angry at Mason, and Mason leaves.
  Fact 0.323: In 'Wizards of Apartment 13B', Dexter turns into Gorog outside the door when no one is looking.
  Fact 0.324: In 'Wizards of Apartment 13B', Max appears in the apartment, and Alex and Harper kick him out.
  Fact 0.325: In 'Wizards of Apartment 13B', Gorog gives Max a flyer for a free camp, and Max accepts.
  Fact 0.326: 'Wizards of Apartment 13B' is part 1 of a 4-part arc.
  Fact 0.327: 'Wizards of Apartment 13B' is the 100th episode.
  Fact 0.328: Gregg Sulkin plays Mason as a special guest star in 'Wizards of Apartment 13B'.
  Fact 0.329: John Rubinstein guest stars as Gorog in 'Wizards of Apartment 13B'.
  Fact 0.330: Frank Pacheco guest stars as Felix in 'Wizards of Apartment 13B'.
  Fact 0.331: Fred Stoller guest stars as Dexter in 'Wizards of Apartment 13B'.
  Fact 0.332: Christopher Douglas Reed guest stars as Ogre in 'Wizards of Apartment 13B'.
  Fact 0.333: Episode 101, 'Ghost Roommate', was directed by David DeLuise and written by Richard Goodman, and aired October 14, 2011 with production code 424 and 4.1 million U.S. viewers.
  Fact 0.334: In 'Ghost Roommate', Alex and Harper have trouble paying the apartment bills, and Dexter recommends getting a roommate.
  Fact 0.335: In 'Ghost Roommate', Alex and Harper find a wealthy ghost named Lucy and let her move in.
  Fact 0.336: In 'Ghost Roommate', Justin orders a robot to help Zeke at the sub station.
  Fact 0.337: In 'Ghost Roommate', Dexter, who is Gorog in disguise, makes an evil robot to spy on Justin and pass information to Gorog.
  Fact 0.338: In 'Ghost Roommate', Lucy explains that her boyfriend Donny disappeared sixty years prior in a plane accident.
  Fact 0.339: In 'Ghost Roommate', Alex tries to set Lucy up with Justin, but he makes matters worse.
  Fact 0.340: In 'Ghost Roommate', Lucy goes on a long date with Mason, which makes Alex jealous.
  Fact 0.341: In 'Ghost Roommate', Alex helps Lucy locate Donny, who had been stranded on an island in the Bermuda Triangle.
  Fact 0.342: In 'Ghost Roommate', Alex realizes she cannot get back home because heavy magnetic currents interfere with her magic.
  Fact 0.343: In 'Ghost Roommate', Mason goes to save Alex after he finds out she left for the Bermuda Triangle.
  Fact 0.344: In 'Ghost Roommate', the robot attacks Justin and Zeke after they find it scanning the spell book.
  Fact 0.345: In 'Ghost Roommate', the robot gives Gorog the spell he needed that he got from the Russos.
  Fact 0.346: In 'Ghost Roommate', Mason and Alex get off the island using the Bermuda shorts given to them by Justin.
  Fact 0.347: Gregg Sulkin plays Mason as a special guest star in 'Ghost Roommate'.
  Fact 0.348: Dan Benson guest stars as Zeke in 'Ghost Roommate'.
  Fact 0.349: Fred Stoller guest stars as Dexter in 'Ghost Roommate'.
  Fact 0.350: Josh Sussman guest stars as Hugh Normous in 'Ghost Roommate'.
  Fact 0.351: Linsey Godfrey guest stars as Lucy in 'Ghost Roommate'.
  Fact 0.352: Travis Caldwell guest stars as Donny in 'Ghost Roommate'.
  Fact 0.353: Michael Carbonaro guest stars as Robot in 'Ghost Roommate'.
  Fact 0.354: 'Ghost Roommate' is part 2 of a 4-part arc.
  Fact 0.355: Jake T. Austin, Maria Canals Barrera and David DeLuise were absent from 'Ghost Roommate'.
  Fact 0.356: Episode 102, 'Get Along, Little Zombie', was directed by Victor Gonzalez and written by Peter Dirksen, and aired October 21, 2011 with production code 425 and 3.4 million U.S. viewers.
  Fact 0.357: In 'Get Along, Little Zombie', Alex and Harper run into Mr. Laritate, who also lives in the hotel.
  Fact 0.358: In 'Get Along, Little Zombie', Felix tells Justin he broke his wand, and Justin says it is fake because he saw batteries in it.
  Fact 0.359: In 'Get Along, Little Zombie', Justin concludes that someone stole Felix's wand.
  Fact 0.360: In 'Get Along, Little Zombie', Dexter shows a zombie to the hall for magical creatures.
  Fact 0.361: In 'Get Along, Little Zombie', Mason messes with the elevator buttons so he can spend more time with Alex, and they land on the second floor.
  Fact 0.362: In 'Get Along, Little Zombie', all the humans discover the mysterious thirteenth floor.
  Fact 0.363: In 'Get Along, Little Zombie', Alex lies that they accidentally got into a secret open house floor.
  Fact 0.364: In 'Get Along, Little Zombie', Mr. Laritate discovers the thirteenth floor and sees Alex, Harper and Mason.
  Fact 0.365: In 'Get Along, Little Zombie', the zombie bites Mr. Laritate and turns him into a zombie.
  Fact 0.366: In 'Get Along, Little Zombie', Alex looks for a spell to turn Mr. Laritate human again.
  Fact 0.367: In 'Get Along, Little Zombie', Mr. Laritate runs away to the substation.
  Fact 0.368: In 'Get Along, Little Zombie', Professor Crumbs questions Felix, who reveals the 13th floor, but Crumbs denies that a 13th floor exists.
  Fact 0.369: In 'Get Along, Little Zombie', Alex and Mason are forced into a dance while trying to sneak the zombie into the substation.
  Fact 0.370: In 'Get Along, Little Zombie', Harper causes a distraction, and they give Mr. Laritate a medicine from the wizard world that turns him human.
  Fact 0.371: In 'Get Along, Little Zombie', Mr. Laritate remembers nothing.
  Fact 0.372: In 'Get Along, Little Zombie', Alex kisses Mr. Laritate on the cheek, and Mason suggests they just be friends.
  Fact 0.373: In 'Get Along, Little Zombie', Alex gets back together with Mason.
  Fact 0.374: In 'Get Along, Little Zombie', Crumbs tells Felix the floor should not exist.
  Fact 0.375: In 'Get Along, Little Zombie', Justin tells them the floor does not exist.
  Fact 0.376: In 'Get Along, Little Zombie', Crumbs thinks there is evil going on.
  Fact 0.377: In 'Get Along, Little Zombie', Dexter comes with dark angel wings and is revealed to have stolen Felix's wand.
  Fact 0.378: In 'Get Along, Little Zombie', Dexter tricks Felix into turning to the dark side in return for the wand.
  Fact 0.379: In 'Get Along, Little Zombie', Felix casts a spell that traps them all on the floor.
  Fact 0.380: In 'Get Along, Little Zombie', Mr. Laritate is dancing back at Waverly Place while Jerry sells chili.
  Fact 0.381: In 'Get Along, Little Zombie', Mr. Laritate eats chili and gets water to get the burn out of his mouth.
  Fact 0.382: Gregg Sulkin plays Mason as a special guest star in 'Get Along, Little Zombie'.
  Fact 0.383: Bill Chott guest stars as Mr. Laritate in 'Get Along, Little Zombie'.
  Fact 0.384: Ian Abercrombie guest stars as Professor Crumbs in 'Get Along, Little Zombie'.
  Fact 0.385: Frank Pacheco guest stars as Felix in 'Get Along, Little Zombie'.
  Fact 0.386: Fred Stoller guest stars as Dexter in 'Get Along, Little Zombie'.
  Fact 0.387: Regan Burns guest stars as Everett in 'Get Along, Little Zombie'.
  Fact 0.388: Jane Carr guest stars as Martha St. Claire in 'Get Along, Little Zombie'.
  Fact 0.389: 'Get Along, Little Zombie' is part 3 of a 4-part arc.
  Fact 0.390: Jake T. Austin and Maria Canals Barrera were absent from 'Get Along, Little Zombie'.
  Fact 0.391: Episode 103, 'Wizards vs. Everything', was directed by Victor Gonzalez and written by Gigi McCreery and Perry Rein, and aired October 28, 2011 with production code 426 and 3.4 million U.S. viewers.
  Fact 0.392: In 'Wizards vs. Everything', the wizards of the 13th floor come out, and Alex explains Dexter's evil.
  Fact 0.393: In 'Wizards vs. Everything', Dexter reveals himself as Gorog and says he is trying to rebuild his army of darkness.
  Fact 0.394: In 'Wizards vs. Everything', Felix uses a spell that makes all the wizards from the 13th floor go with them, leaving Alex, Justin and Harper behind.
  Fact 0.395: In 'Wizards vs. Everything', Justin realizes only mortals can go through the trashcan.
  Fact 0.396: In 'Wizards vs. Everything', Harper arrives in the wizard lair after Alex convinces her to go through the trashcan.
  Fact 0.397: In 'Wizards vs. Everything', Gorog takes the kidnapped wizards to his evil lair to make them evil.
  Fact 0.398: In 'Wizards vs. Everything', Gorog tricks Hugh Normous into becoming one of the evil wizards in his army.
  Fact 0.399: In 'Wizards vs. Everything', Professor Crumbs fakes becoming evil when Gorog plans to make him evil.
  Fact 0.400: In 'Wizards vs. Everything', Harper contacts Max and tells him about Gorog.
  Fact 0.401: In 'Wizards vs. Everything', Max suggests they look for spells in the wizard books.
  Fact 0.402: In 'Wizards vs. Everything', Gorog makes the wizard army dig a hole to the atmosphere of the wizard world, so they can take over it.
  Fact 0.403: In 'Wizards vs. Everything', Gorog tricks Mason into joining his army after Mason refuses.
  Fact 0.404: In 'Wizards vs. Everything', Gorog makes Felix send a black hole to suck Alex and Justin in.
  Fact 0.405: In 'Wizards vs. Everything', Gorog gives the kidnapped wizards their wands, but Crumbs refuses to let them take over the wizard world.
  Fact 0.406: In 'Wizards vs. Everything', Felix gets rid of Crumbs on Gorog's order.
  Fact 0.407: In 'Wizards vs. Everything', Crumbs arrives at the wizard lair as the black hole nearly sucks Alex and Justin in.
  Fact 0.408: In 'Wizards vs. Everything', Max suggests they put a black hole in the wizard lair.
  Fact 0.409: In 'Wizards vs. Everything', Max goes in and rescues Alex and Justin.
  Fact 0.410: In 'Wizards vs. Everything', Crumbs tells them to use their magic to stop Gorog.
  Fact 0.411: In 'Wizards vs. Everything', Mason tries to convince Alex to join Gorog.
  Fact 0.412: In 'Wizards vs. Everything', Gorog reveals Juliet, young again, Justin's ex-girlfriend, and she convinces Justin to join.
  Fact 0.413: In 'Wizards vs. Everything', Alex surrenders, and Max is forced to as well.
  Fact 0.414: In 'Wizards vs. Everything', Alex, Max and Justin use their combined magic to get rid of Gorog.
  Fact 0.415: In 'Wizards vs. Everything', all the supernatural beings are freed from Gorog's influence.
  Fact 0.416: In 'Wizards vs. Everything', Juliet and Justin get back together.
  Fact 0.417: In 'Wizards vs. Everything', Alex tricks Harper into moving into the Russos' basement by making her think all the homeless wizards and supernatural creatures will stay.
  Fact 0.418: Gregg Sulkin plays Mason as a special guest star in 'Wizards vs. Everything'.
  Fact 0.419: Bridgit Mendler guest stars as Juliet van Heusen, as special guest star, in 'Wizards vs. Everything'.
  Fact 0.420: Ian Abercrombie guest stars as Professor Crumbs in 'Wizards vs. Everything'.
  Fact 0.421: John Rubinstein guest stars as Gorog in 'Wizards vs. Everything'.
  Fact 0.422: Frank Pacheco guest stars as Felix in 'Wizards vs. Everything'.
  Fact 0.423: Fred Stoller guest stars as Dexter in 'Wizards vs. Everything'.
  Fact 0.424: Josh Sussman guest stars as Hugh Normous in 'Wizards vs. Everything'.
  Fact 0.425: Christopher Douglas Reed guest stars as Ogre in 'Wizards vs. Everything'.
  Fact 0.426: 'Wizards vs. Everything' is part 4 of a 4-part arc.
  Fact 0.427: Maria Canals Barrera, who plays Theresa Russo, was absent from 'Wizards vs. Everything'.
  Fact 0.428: David DeLuise, who plays Jerry Russo, was absent from 'Wizards vs. Everything'.
  Fact 0.429: Episode 104, 'Rock Around the Clock', was directed by Guy Distad and written by Robert Boesel, and aired November 4, 2011 with production code 414 and 3.8 million U.S. viewers.
  Fact 0.430: In 'Rock Around the Clock', the landlord of the Russos' building decides to sell the sub shop, evicting the Russos from the shop, their apartment and their lair, which holds their portal.
  Fact 0.431: In 'Rock Around the Clock', without the portal the Russos lose all contact with the wizard world.
  Fact 0.432: In 'Rock Around the Clock', the Russo family and Harper travel back to 1957 to stop Jerry's father from selling the shop to the landlord.
  Fact 0.433: In 'Rock Around the Clock', Jerry's father agrees not to sell the shop, and the Russos return to present day.
  Fact 0.434: In 'Rock Around the Clock', the Russos accidentally leave Harper behind in 1957 when she is distracted by a woman with a poodle.
  Fact 0.435: In 'Rock Around the Clock', Harper suggests the woman put a picture of a poodle on her skirt, creating the poodle skirt.
  Fact 0.436: In 'Rock Around the Clock', back in present day the sub shop is obsolete, boarded up and empty, with the subway car and the lair missing.
  Fact 0.437: In 'Rock Around the Clock', the Russos realize they messed with the fabric of time.
  Fact 0.438: In 'Rock Around the Clock', Theresa realizes they left Harper in 1957 and says they will have to go back.
  Fact 0.439: In 1957, Jerry's father reveals he did not sell the restaurant, but the restaurant failed to make enough business and he was forced to close it.
  Fact 0.440: In 'Rock Around the Clock', Justin realizes that when Jerry's father lost the restaurant, he moved out of the building, so the lair disappeared in present day.
  Fact 0.441: In 'Rock Around the Clock', Harper enrolled at Tribeca Prep as soon as she was forgotten in 1957, because she did not want to ruin her perfect attendance record.
  Fact 0.442: In 'Rock Around the Clock', Harper decides to stay in the past because she finds new popularity in 1957.
  Fact 0.443: In 'Rock Around the Clock', Max introduces the high-five to several students at Tribeca.
  Fact 0.444: In 'Rock Around the Clock', Alex realizes that making the sub shop the 1957 high school hangout will improve business.
  Fact 0.445: In 'Rock Around the Clock', the jukebox is broken, and Max plugs his MP3 player into the jukebox.
  Fact 0.446: In 'Rock Around the Clock', Harper uses her popularity to get the students dancing and having fun at the shop, and business peaks.
  Fact 0.447: In 'Rock Around the Clock', the Russos return to present day, where the lair and the sub shop are back.
  Fact 0.448: In 'Rock Around the Clock', Jerry owns the entire building, and the landlord now owns a Janitor service instead.
  Fact 0.449: In 'Rock Around the Clock', the high-five is now called a Max.
  Fact 0.450: In 'Rock Around the Clock', Alex remembers they forgot Harper in 1957, and they go back and get her.
  Fact 0.451: In 'Rock Around the Clock', the Russos accidentally end up in 1977 twice, thanks to Justin.
  Fact 0.452: Brendan Bradley guest stars as Hank in 'Rock Around the Clock'.
  Fact 0.453: Carlo Michael Mancini guest stars as Lenny Hune in 'Rock Around the Clock'.
  Fact 0.454: Episode 105, 'Harperella', was directed by Victor Gonzalez and written by Richard Goodman and Justin Varava, and aired November 18, 2011 with production code 427 and 3.5 million U.S. viewers.
  Fact 0.455: In 'Harperella', Harper is reading a storybook to children on Waverly Place when Alex pushes her away.
  Fact 0.456: In 'Harperella', the Wizard Storybook has the power of turning what the person reads real.
  Fact 0.457: In 'Harperella', Harper is teleported into the loft, where Theresa, her wicked stepmother, calls her Harperella and makes her do chores.
  Fact 0.458: In 'Harperella', Justin and Max are Harper's evil stepbrothers.
  Fact 0.459: In 'Harperella', Alex appears as Harper's fairy godmother.
  Fact 0.460: In 'Harperella', Max says Prince Charming has decided to use the Substation as the ballroom for the royal party.
  Fact 0.461: In 'Harperella', Alex uses a spell to turn Harper's bookdress into a princess gown and glass bowls into glass slippers.
  Fact 0.462: In 'Harperella', Alex turns the hot dog stand into a carriage to take Harper to the party.
  Fact 0.463: In 'Harperella', Harper dances with Prince Charming, Zeke.
  Fact 0.464: In 'Harperella', at the stroke of midnight Harper leaves her glass slipper behind.
  Fact 0.465: In 'Harperella', Justin, Max and Zeke, with pig noses, rush into the substation being chased by the big bad wolf, Mason.
  Fact 0.466: In 'Harperella', Cinderella and the three little pigs stories were blended together because some pages were missing.
  Fact 0.467: In 'Harperella', Alex tries a page from Max's favorite magic trick book, and David Copperfield appears and does magic tricks.
  Fact 0.468: In 'Harperella', Alex tries a page from Justin's science book, and a caveman appears who has a thing for Harper.
  Fact 0.469: In 'Harperella', the caveman is jealous and tries to attack David Copperfield.
  Fact 0.470: In 'Harperella', Alex finds the right pages and the story goes back to Cinderella.
  Fact 0.471: In 'Harperella', Theresa tries to wear the slipper but fails, and Harper fits it.
  Fact 0.472: In 'Harperella', Harper and Zeke dance at the royal party, and the world returns to normal.
  Fact 0.473: In 'Harperella', Alex planned for Harper and Zeke to dance, but they were really bad, so the ball dance turned into a clogging dance.
  Fact 0.474: David Copperfield guest stars as himself in 'Harperella'.
  Fact 0.475: Gregg Sulkin plays Mason as a special guest star in 'Harperella'.
  Fact 0.476: Dan Benson guest stars as Zeke in 'Harperella'.
  Fact 0.477: David DeLuise, who plays Jerry Russo, was absent from 'Harperella'.
  Fact 0.478: Episode 106, 'Who Will Be the Family Wizard', was directed by Victor Gonzalez and written by Vince Cheung and Ben Montanio for Part 1 and Todd J. Greenwald for Part 2, and aired January 6, 2012 with production codes 428 and 429 and 9.8 million U.S. viewers.
  Fact 0.479: In 'Who Will Be the Family Wizard', Professor Crumbs visits during a dinner Alex made for the family and reveals the Russo children can finally have their family wizard competition.
  Fact 0.480: In 'Who Will Be the Family Wizard', round one of the competition is a trivia round about magic.
  Fact 0.481: In 'Who Will Be the Family Wizard', Zeke smelled a purple substance in the lair and turned purple.
  Fact 0.482: In 'Who Will Be the Family Wizard', a griffin kidnaps Zeke and Harper.
  Fact 0.483: In 'Who Will Be the Family Wizard', Alex, Justin and Max use their three time-outs to rescue their friends.
  Fact 0.484: In 'Who Will Be the Family Wizard', the Russo children are disqualified for being gone too long.
  Fact 0.485: In 'Who Will Be the Family Wizard', the Russos lose their magic and become mortals when the lair disappears.
  Fact 0.486: In 'Who Will Be the Family Wizard', Justin and Max begin to hate Alex.
  Fact 0.487: In 'Who Will Be the Family Wizard', Jerry decides to sell the sub shop.
  Fact 0.488: In 'Who Will Be the Family Wizard', the kids go a day without magic and reopen and run the shop.
  Fact 0.489: In 'Who Will Be the Family Wizard', the host reveals the griffin attack was meant for Professor Crumbs and the weeks without magic were tests of the family bond.
  Fact 0.490: In 'Who Will Be the Family Wizard', the final round of the competition is a massive labyrinth where the first out wins.
  Fact 0.491: In 'Who Will Be the Family Wizard', Justin makes it out first and is declared the Family Wizard.
  Fact 0.492: In 'Who Will Be the Family Wizard', Justin declines the title because Alex was about to get out first and came back to help him.
  Fact 0.493: In 'Who Will Be the Family Wizard', Alex is declared the true family wizard.
  Fact 0.494: In 'Who Will Be the Family Wizard', Professor Crumbs retires as Headmaster of WizTech and declares Justin the new headmaster, granting him full wizard powers.
  Fact 0.495: In 'Who Will Be the Family Wizard', Jerry decides to pass down the sub shop to Max one day, and Max happily accepts.
  Fact 0.496: In 'Who Will Be the Family Wizard', the Russo family ends the episode hugging and gathering together, with Alex saying they are all finally happy at the same time.
  Fact 0.497: Gregg Sulkin plays Mason as a special guest star in 'Who Will Be the Family Wizard'.
  Fact 0.498: Bridgit Mendler guest stars as Juliet van Heusen, as special guest star, in 'Who Will Be the Family Wizard'.
  Fact 0.499: Dan Benson guest stars as Zeke in 'Who Will Be the Family Wizard'.
  Fact 0.500: Ian Abercrombie guest stars as Professor Crumbs in 'Who Will Be the Family Wizard'.
  Fact 0.501: Andy Kindler guest stars as Chancellor Tootietootie in 'Who Will Be the Family Wizard'.
  Fact 0.502: 'Who Will Be the Family Wizard' is an hour-long special.
Sentence 1: In the episode , `` Three Maxes and a Little Lady '' , Alex and Justin accidentally turn Max into a little girl , Maxine , portrayed by Bailee Madison . She ends up making Alex jealous when their father prefers Maxine over Alex . Maxine remains until `` Back to Max '' . In the episode `` Everything 's Rosie for Justin '' , Justin falls in love with Rosie , a guardian angel , but at the end of `` Dancing with Angels '' she becomes an Angel of Darkness . In `` Zeke Finds Out '' , the Russos finally reveal to Zeke that they are wizards . In `` Wizard of the Year '' , Alex is crowned Wizard of the Year for saving the world from the angels of darkness , and is reinstated in the Wizards Competition . In `` Justin 's Back In '' , Justin is reinstated in the Wizard Competition , after his class of delinquent wizards passes .
  Fact 1.0: In the episode 'Three Maxes and a Little Lady', Alex and Justin accidentally turn Max into a little girl named Maxine.
  Fact 1.1: Maxine is portrayed by Bailee Madison.
  Fact 1.2: Maxine makes Alex jealous when their father prefers Maxine over Alex.
  Fact 1.3: Maxine remains a little girl until 'Back to Max'.
  Fact 1.4: In 'Everything's Rosie for Justin', Justin falls in love with Rosie, a guardian angel.
  Fact 1.5: At the end of 'Dancing with Angels', Rosie becomes an Angel of Darkness.
  Fact 1.6: In 'Zeke Finds Out', the Russos finally reveal to Zeke that they are wizards.
  Fact 1.7: In 'Wizard of the Year', Alex is crowned Wizard of the Year for saving the world from the angels of darkness.
  Fact 1.8: In 'Wizard of the Year', Alex is reinstated in the Wizards Competition.
  Fact 1.9: In 'Justin's Back In', Justin is reinstated in the Wizard Competition after his class of delinquent wizards passes.

Retrieved items:
<item 1>
Wizards of Waverly Place (season 4)
After her first day of school , Maxine laments that she has no friends , which leads Harper to insist Maxine have a slumber party ( which is really what Harper
wants because she has never had a slumber party ) , that eventually becomes a disaster . Tina reveals that Rosie was a good angel , and her teacher however ,
Gorog reached her before her transport arrived and corrupted her . Alex and Tina go to the Dark Realm to save Justin . Alex borrows a pair of wings from the
guardian angels . Alex takes the Moral Compass and tries to turn it to good but Justin stops her and then Rosie used her good angel side and they fly up and
when they land , Justin turns the compass to good . Tina and Alex take it and run . When Rosie and Justin kiss , Rosie turns into a good angel ( with white
wings ) , and Justin loses the dark wings . Guest stars : Bill Chott as Mr.
</item 1>

<item 2>
Wizards of Waverly Place (season 4)
Too fast for Maxine , Justin beats her , and Maxine is hurt ( physically ) . Jerry and Theresa rush to her side , caring for Maxine more than they care that
Justin beat Maxine in karate . Justin leaves , and Alex leaves after him , heartbroken . Back at home , Jerry tells Alex that he fell for Maxine because she
reminded him of Alex when she was little and they bond again . Meanwhile , Zeke thinks the Russos hate him , but really it was just Harper 's alibi in order to
keep him away from the Sub Station so as not to make him suspicious about Max 's disappearance and Maxine 's appearance . Guest stars : Bailee Madison as Maxine
, Dan Benson as Zeke , Lanny Joon as Sensei Absent : Jake T. Austin as Max Russo 86 7 `` Everything 's Rosie for Justin '' Victor Gonzalez Justin Varava
February 4 , 2011 ( 2011 - 02 - 04 ) 407 3.9 Justin and his delinquent class have a wizard wand dance assessment to do which will get them back in Wiztech .
</item 2>

<item 3>
Wizards of Waverly Place (season 4)
When they all fail , Alex suspects something is not right . The truth soon uncovered -- the class had actually passed , but the historian who checked the exams
was revealed to be evil , and had lied about the exam scores . He tries to attack Justin 's class , so Justin must stop the historian , and save Alex. but one
of the students in the class is able to stop him by pulling the most powerful wand in the wizard world out of a crystal ball and using it . This means that he
is actually the descendant of a famous wizard who had previously been thought to have no living descendants . Justin 's class is revealed to have passed the
final exam , so they are readmitted into WizTech and Justin is officially back in the family wizard competition . Meanwhile , Jerry and Theresa realize that
they never saved any of Max 's childhood accomplishments , so they try to recreate them with the help of Harper . During the credits , it is revealed that Max
had kept his favorite memories all along .
</item 3>

<item 4>
Wizards of Waverly Place (season 4)
Laritate , Frank Pacheco as Felix , Bridgit Mendler as Juliet van Heusen , Daniel Samonas as Dean Moriarty , Bailee Madison as Maxine Russo , Shane Harper as
Fidel , Dan Benson as Zeke Beakerman , John Rubinstein as Gorog , Andy Kindler as Chancellor Tootietootie , Fred Stoller as Dexter , Leven Rambin as Rosie ,
China Anne McClain as Tina , Kari Wahlgren as Helen , Cameron Sanders as Nelvis , Josh Sussman as Hugh Normous , Jackie Evancho as Herself , McKaley Miller as
Talia , Valente Rodriguez as Muy Macho , and Nick Roux as Chase Riprock . Cast ( edit ) Selena Gomez as Alex Russo David Henrie as Justin Russo Jake T. Austin
as Max Russo Jennifer Stone as Harper Finkle Maria Canals Barrera as Theresa Russo David DeLuise as Jerry Russo Episodes ( edit ) Main article : List of Wizards
of Waverly Place episodes This season consists of 27 episodes . Wizards of Waverly Place Season 4 episodes No . overall No.
</item 4>

<item 5>
Wizards of Waverly Place (season 4)
They then shrink it and go into Mason 's mouth . While there , Alex , Max , and Justin see Mason 's thoughts , which are all of Alex . They get Dean out , and
Alex , when Harper , Max , and Justin leave , Alex tells Dean that he was knocked out and the doctor 's solution was for them all to dress up as cows . Dean
then gives her his offer once again : he wants to get back with her . Alex tells him ' no ' , and then gets back together with Mason , with deciding to get back
to the Wizard Competition . Special guest star : Gregg Sulkin as Mason Guest stars : Daniel Samonas as Dean , Frank Pacheco as Felix , Shoshana Bush as Tyler 84
5 `` Three Maxes and a Little Lady '' Victor Gonzalez Richard Goodman January 7 , 2011 ( 2011 - 01 - 07 ) 405 4.0 Alex joins Justin 's wizard class to try to
move up in the competition . Max joins a sophisticated wizard society . They suggest he move the wizard competition up and he moves it to a few days away .
</item 5>

<item 6>
Wizards of Waverly Place (season 4)
Alex , Justin and Max use their three time - outs to go and rescue their friends . They make it back , only to discover that they have been gone too long and
have been disqualified from the competition . They all return home , where the lair disappears and they all lose their magic , thus becoming mortals . Justin
and Max begin to hate Alex because of her insistence on saving Zeke and Harper resulting in them losing . Convinced that the loss of their powers has ruined the
family , Jerry decides to sell the sub shop . The kids go for a day without magic , during which , slowly gaining back trust in each other as they reopen and
run the shop . Suddenly , they are returned to the area of the Wizard Competition , where the host reveals that the griffin attack ( which was actually meant
for Professor Crumbs ) and the weeks they went without magic were tests to test their family bond . They enter the final round of the competition , a massive
labyrinth . The first out of the maze will win . Justin makes it out first and is declared the Family Wizard .
</item 6>

<item 7>
Wizards of Waverly Place (season 4)
Guest stars : Bill Chott as Mr. Laritate , Bailee Madison as Maxine , Leven Rambin as Rosie , John Rubinstein as Gorog , China McClain as Tina , Amy Tolsky as
Florence Note : This is a one - hour special . Absent : Jake T. Austin as Max Russo 89 10 `` Back To Max '' Guy Distad Todd J. Greenwald March 11 , 2011 ( 2011
- 03 - 11 ) 411 3.7 Justin invites Professor Crumbs to check on his delinquent wizards class , to see how their wizard training is progressing . During the
conversation , Maxine interrupts , causing Alex and Justin to panic since they do not know how to explain `` Maxine '' , and they try to find a way to turn
Maxine back to Max . Meanwhile , Harper takes a role in the school 's `` Spirit of America '' play , only to be replaced by Maxine . Guest stars : Bill Chott as
Mr.
</item 7>

<item 8>
Wizards of Waverly Place (season 4)
Justin makes it out first and is declared the Family Wizard . However , he decides he can not accept this because Alex was about to get out first : Justin had
been trapped by magical vines and Alex , near the exit , came back to help . Alex is thus declared the true family wizard . Professor Crumbs , proud of Justin
's integrity in telling the truth , declares that he is going to retire as Headmaster of Wiz - Tech and declares Justin the new headmaster , granting him full
wizard powers . Considering Max is the only Russo child that does not get powers or becomes a full wizard , Jerry thus decides to one day pass down the sub shop
to Max , which he happily accepts . It ends with the Russo family hugging and gathering together with Alex stating that they are all finally happy at the same
time . Special guest stars : Gregg Sulkin as Mason , Bridgit Mendler as Juliet van Heusen Guest stars : Dan Benson as Zeke , Ian Abercrombie as Professor Crumbs
, Andy Kindler as Chancellor Tootietootie Note : This is an hour long special .
</item 8>

<item 9>
Wizards of Waverly Place (season 4)
She ends up making Alex jealous when their father prefers Maxine over Alex . Maxine remains until `` Back to Max '' . In the episode `` Everything 's Rosie for
Justin '' , Justin falls in love with Rosie , a guardian angel , but at the end of `` Dancing with Angels '' she becomes an Angel of Darkness . In `` Zeke Finds
Out '' , the Russos finally reveal to Zeke that they are wizards . In `` Wizard of the Year '' , Alex is crowned Wizard of the Year for saving the world from
the angels of darkness , and is reinstated in the Wizards Competition . In `` Justin 's Back In '' , Justin is reinstated in the Wizard Competition , after his
class of delinquent wizards passes . Meanwhile , Alex 's relationship with Mason is jeopardized again when a beast tamer , Chase Riprock , falls in love with
Alex and Mason gets jealous . This results in Alex breaking up with Mason . Alex , Justin and Max then save the world from being destroyed by an asteroid .
Later , Alex and Harper move into an apartment building with a secret 13th floor for wizards and other creatures in the wizard world .
</item 9>

<item 10>
Wizards of Waverly Place (season 4)
Guest stars : Bill Chott as Mr. Laritate , Ian Abercrombie as Professor Crumbs , Bailee Madison as Maxine , Cameron Sanders as Nelvis , LJ Benet as Little
Crumbs , Jackie Evancho as Choir Girl Note : Jake T. Austin returns as Max near the end of the episode . Bailee Madison marks her final appearance as Maxine in
this episode . 90 11 `` Zeke Finds Out '' David DeLuise Peter Dirksen April 8 , 2011 ( 2011 - 04 - 08 ) 412 3.0 When Alex gets bored of Zeke 's failing magic
tricks , she decides to use magic to make Zeke 's tricks come true . Everything goes downhill when Zeke tells Harper he believes he is a wizard and is now
booking a magic act at the sub station for a kid 's birthday party . Since Justin and Harper are tired of Alex ruining things all the time , they decide to
leave everything up to her .
</item 10>

<item 11>
Wizards of Waverly Place (season 4)
The judges rule Alex and Justin guilty , and Professor Crumbs sentences them both to be demoted to level one in the Family Wizard Competition , making them
behind Max by two levels . Meanwhile , Max sets up traps in the Sub Station for the `` government '' , but ends up falling for one of them . Special guest star
: Gregg Sulkin as Mason Guest star : Ian Abercrombie as Professor Crumbs 81 `` Alex Gives Up '' Victor Gonzalez Todd J. Greenwald November 27 , 2010 ( 2010 - 11
- 27 ) 402 N / A Alex decides to give up the wizard competition to spend more time with Mason and thinks that it does not matter since Max is all the way in the
lead , but Chancellor Tootietootie tells Alex that non-wizards and werewolves can not date , because the werewolf always eats the human . Max 's picture on the
front of Future Wizards magazine attracts the daughter of a family of Cucuys ( mythical Latino monster ) and they invite him to a dinner party on their yacht .
</item 11>

<item 12>
Wizards of Waverly Place (season 4)
Justin takes Maxine to her ( Max 's ) karate class and Maxine kicks Justin 's butt . After the class , Alex decides to make Jerry 's favorite sandwich in order
to win his love back , but Maxine comes along with Justin , announcing that she beat Justin in karate , and Jerry immediately falls for her cuteness again .
More jealous than ever , Alex comes back with Justin to Maxine 's karate class with their parents , having a slight idea of knowing how to change Maxine back to
Max . They cast spells on Maxine , Justin using the spell he used on Max that turned him into Maxine , and Alex using the reverse spell . Unfortunately , it
only makes Maxine cuter , which makes her furious . Instead of going against the person she was supposed to , she demands that she kicks either Alex or Justin
's butt . Justin goes against her , but seeing that he would lose , Alex casts a spell on Justin to make him a karate master . Too fast for Maxine , Justin
beats her , and Maxine is hurt ( physically ) .
</item 12>

<item 13>
Wizards of Waverly Place (season 4)
However , it turns out to be a trap made by Gorog to capture the wizards who live in the same floor to make them join the dark side and rule the wizard world .
He is defeated and destroyed by Alex , Justin and Max who were using the Power of Three . During this , Alex and Mason get back together and , after a long time
, Justin finally gets back together with Juliet . Finally , in the hour - long series finale , Alex , Justin , and Max compete in the family wizard competition
. Alex wins and gains full wizardry ; Justin becomes a full wizard as well when Professor Crumbs reveals he is retiring as headmaster of WizTech and passes the
position to Justin . Jerry also decides to pass down the Waverly Sub Station to Max one day since he is the only child who is not a wizard anymore . The series
ends with hugging and Alex saying that they are all happy . Guest stars and recurring cast include : Gregg Sulkin as Mason Greybeck , Ian Abercrombie as
Professor Crumbs , David Barrera as Carlos Cucuy , Samantha Boscarino as Lisa Cucuy , Bill Chott as Mr.
</item 13>

<item 14>
Wizards of Waverly Place (season 4)
The class fails , but Justin starts dating Rosie . Guest stars : Bailee Madison as Maxine , Frank Pacheco as Felix , Leven Rambin as Rosie , Diane Delano as
Penny , Chris Coppola as Customer , Cameron Sanders as Nelvis Absent : Jake T. Austin as Max Russo 87 8 `` Dancing with Angels '' Victor Gonzalez Richard
Goodman February 11 , 2011 ( 2011 - 02 - 11 ) 408 4.5 Justin and Rosie start dating but when their date gets ruined , they want a second date . Alex suggests an
Angel Club in Los Angeles , but Rosie says that only Angels are allowed . Maxine will not tell their parents as long as Alex brings her back an Ozzy Osbourne
stone . After Justin , Harper and Alex sneak in along with Rosie , Zeedrik asks them if they are angels and they say they are . Back at the sub shop , Theresa
and Jerry question Maxine to find out where Justin , Alex and Harper are , and Maxine does not say , so they force her to join a Pageant in order for her to
tell them where they are .
</item 14>

<item 15>
Wizards of Waverly Place (season 4)
Things get bad at the angel club when Alex and Harper can not fly , until Justin secretly pulls out his wand and gives Harper flying powers . Zeedrik still
questions them by giving them a test to sing while playing the harp . Though Alex , Justin , and Harper fail to do so , they are accepted as `` angels '' until
the key - chain of Ozzy Osbourne 's star reverts to normal . Zeedrik believes they are really angels of darkness , causing everyone in the club to run off ,
even Rosie . Rosie comes back at the end of the episode to comfort Justin , but when they both look over the city , Rosie 's wings are shown to be black , the
color of an angel of darkness ' wings , but Justin does not see because he is looking forward . Meanwhile , Maxine ends up winning the beauty pageant , making
Jerry and Theresa celebrate . Guest stars : Bailee Madison as Maxine , Leven Rambin as Rosie , Ransford Doherty as Zeedrik Absent : Jake T. Austin as Max Russo
88 9 `` Wizards vs.
</item 15>

<item 16>
Wizards of Waverly Place (season 4)
They suggest he move the wizard competition up and he moves it to a few days away . Max quits the society because he finds out that they are taking advantage of
him . Alex and Justin transform into Max in an attempt to change the date of the family wizard competition back to its original date and succeed . In the end of
the episode they accidentally turn Max indefinitely into a little girl . Guest stars : Bailee Madison as Maxine , Frank Pacheco as Felix , Kari Wahlgren as
Helen , Shane Harper as Fidel Note : Bailee Madison begins her recurring role as Maxine , the female Max in this episode . Jake T. Austin was absent in four
other episodes and returns at the end of the tenth episode `` Back to Max '' . 85 6 `` Daddy 's Little Girl '' Robbie Countryman Gigi McCreery & Perry Rein
January 21 , 2011 ( 2011 - 01 - 21 ) 406 3.4 With Max still a little girl , their parents pay more attention to Max ( Maxine ) , and Alex becomes jealous .
</item 16>

<item 17>
Wizards of Waverly Place (season 4)
Claire Note : This is part 3 of a 4 - part arc . Absent : Jake T. Austin as Max Russo , Maria Canals Barrera as Theresa Russo 103 24 `` Wizards vs. Everything
'' Victor Gonzalez Gigi McCreery & Perry Rein October 28 , 2011 ( 2011 - 10 - 28 ) 426 3.4 The wizards of 13th floor come out and Alex explains Dexter 's evil .
Dexter reveals himself as Gorog , and that he is trying to rebuild his army of darkness . Felix uses a spell that makes all the wizards from the 13th floor go
with them , so they can make them all evil , all except Alex , Justin , and Harper , who are left behind . A trashcan tells them to go through it , however Alex
ends up in the room again . Justin realizes only mortals can go through it . Alex convinces Harper into going through it , Harper then arrives in the wizard
lair . Gorog takes the kidnapped wizards to his evil lair , where he plans to make them evil .
</item 17>

<item 18>
Wizards of Waverly Place (season 4)
In the end Mason 's parents like her as a werewolf and she says to him that they do not know the real her . She begins to leave and he says that he truly loves
Alex to his parents and that she is a wizard . She changes back to a wizard and Mason turns back to human form . After the parents find out they try to eat her
and Mason and Alex make a near escape . Meanwhile Max makes his parents ' food taste like kid food in order to make it taste good . Afterwards Jerry and Theresa
eat it , and as a result they act like little kids . Justin thinks he will have to fix it but Max comments on how he does not need help , as he will be the
future family wizard . Max uses another spell on cookies to make them older , but they turn into teenagers . Finally , Justin uses a spell on a pizza to turn
them back into their regular selves .
</item 18>

<item 19>
Wizards of Waverly Place (season 4)
During the credits , it is revealed that Max had kept his favorite memories all along . Special guest star : Tim Conway as Cragmont Guest stars : Ian
Abercrombie as Professor Crumbs , Frank Pacheco as Felix , Cameron Sanders as Nelvis 98 19 `` Alex the Puppetmaster '' Victor Gonzalez Gigi McCreery & Perry
Rein September 16 , 2011 ( 2011 - 09 - 16 ) 421 3.0 Alex and Harper decide to do a puppet show to raise money for a new apartment and Zeke and Justin help them
. But Alex forgets to write the lines for the show . Harper gets mad and decides to do a show of her own and makes her puppets act like the way Alex treats her
. Alex makes Justin and Zeke puppets for her show and steals Harper 's crowd which makes Harper upset . Then Alex apologizes to Harper using the puppets .
Meanwhile , Talia 's parents meet Theresa and Jerry for the first time , but it does not go well . Justin puts a spell on Talia 's parents to forget they ever
meet Theresa and Jerry .
</item 19>

<item 20>
Wizards of Waverly Place (season 4)
Mason goes to save Alex after he finds out that she had left for the Bermuda Triangle . The robot attacks Justin and Zeke after they find him scanning the spell
book . Mason and Alex manage to get off of the island using the Bermuda shorts given to them by Justin . The robot is shown giving Gorog the spell he needed
that he got from the Russos . Special guest star : Gregg Sulkin as Mason Guest stars : Dan Benson as Zeke , Fred Stoller as Dexter , Josh Sussman as Hugh
Normous , Linsey Godfrey as Lucy , Travis Caldwell as Donny , Michael Carbonaro as Robot Note : This is part 2 of a 4 - part arc . Absent : Jake T. Austin as
Max Russo , Maria Canals Barrera as Theresa Russo , David DeLuise as Jerry Russo 102 23 `` Get Along , Little Zombie '' Victor Gonzalez Peter Dirksen October 21
, 2011 ( 2011 - 10 - 21 ) 425 3.4 Alex and Harper are going to their apartment when they run into Mr. Laritate , who also lives in the hotel .
</item 20>
=== END ITEM id=36f593e83c027d0b ===

=== ITEM id=86fb951afc7e1502 ===
Gold sentences and facts:
Sentence 0:  He received an excellent education in both Arabic and Greek, having studied Arabic grammar with the famous poet Abul ʿAla Al-Maʿarri.
  Fact 0.0: He received an excellent education in Arabic.
  Fact 0.1: He received an excellent education in Greek.
  Fact 0.2: He studied Arabic grammar with the famous poet Abul ʿAla Al-Maʿarri.
Sentence 1: Abul ʿAla Al-Maʿarri (Arabic أبو العلاء المعري "Abū al-ʿAlāʾ al-Maʿarrī ", full name أبو العلاء أحمد بن عبد الله بن سليمان التنوخي المعري "Abū al-ʿAlāʾ Aḥmad ibn ʿAbd Allāh ibn Sulaimān al-Tanūẖī al-Maʿarrī "; December 973 – May 1057) was a blind Arab philosopher, poet, and writer.
  Fact 1.0: Abul ʿAla Al-Maʿarri's Arabic name is أبو العلاء المعري (Abū al-ʿAlāʾ al-Maʿarrī).
  Fact 1.1: Abul ʿAla Al-Maʿarri's full name is أبو العلاء أحمد بن عبد الله بن سليمان التنوخي المعري (Abū al-ʿAlāʾ Aḥmad ibn ʿAbd Allāh ibn Sulaimān al-Tanūẖī al-Maʿarrī).
  Fact 1.2: Abul ʿAla Al-Maʿarri was born in December 973.
  Fact 1.3: Abul ʿAla Al-Maʿarri died in May 1057.
  Fact 1.4: Abul ʿAla Al-Maʿarri was blind.
  Fact 1.5: Abul ʿAla Al-Maʿarri was an Arab philosopher.
  Fact 1.6: Abul ʿAla Al-Maʿarri was an Arab poet.
  Fact 1.7: Abul ʿAla Al-Maʿarri was an Arab writer.

Retrieved items:
<item 1>
Abd Allah ibn Abbas
Abd Allah ibn Abbas (Arabic: عبد الله ابن عباس‎ ‎ ) or ′Abd Allah ibn al-′Abbas otherwise called (Ibn Abbas; Al-Habr; Al-Bahr; The Doctor; The Sea) was born c.
619 CE.

 He was the son of Al-‘Abbas ibn ‘Abd al-Muttalib, an uncle of the Islamic prophet Muhammad, and a nephew of the Maymunah bint al-Harith, who later became
Muhammad's wife.

 He was one of Muhammad's cousins and one of the early Qur'an scholars.
</item 1>

<item 2>
Al-Maʿarri
Abul ʿAla Al-Maʿarri (Arabic أبو العلاء المعري "Abū al-ʿAlāʾ al-Maʿarrī ", full name أبو العلاء أحمد بن عبد الله بن سليمان التنوخي المعري "Abū al-ʿAlāʾ Aḥmad
ibn ʿAbd Allāh ibn Sulaimān al-Tanūẖī al-Maʿarrī "; December 973 – May 1057) was a blind Arab philosopher, poet, and writer.

 Al-Maʿarri held and expressed an irreligious world view which was met with controversy, but in spite of it, he is regarded as one of the greatest classical
Arabic poets.
</item 2>

<item 3>
Arabian Nights and Days
Arabian Nights and Days (1979) is a novel by Egyptian writer Naguib Mahfouz, winner of the Nobel Prize for Literature.

 The novel serves as a sequel and companion piece for "One Thousand and One Nights" and includes many of the same characters that appeared in the original work
such as Shahryar, Scheherazade, and Aladdin.
</item 3>

<item 4>
Mohammed al-Hazmiri
Abu Abd Allah Mohammed ibn Mohammed ibn Abd Allah ibn Tijillat al-Hazmiri al-Marrakushi (born in Nafis, near Aghmat fl.

 1320) was a Moroccan writer of the 14th century, member of the zawiyya Hazmiriyya and author of "Itimid al-aynayn wa-nushat an-nazir in fi manaqib al-ahawayn
Abi Zayd wa-Abi Abd Allah al-Hazmiryyayn".

 This work, written in the beginning of the 14th century, during the reign of the Merinid dynasty is about the Hazmiri saints of Aghmat, father Abd al-Karim,
the founder of the aforesaid zawiyya, his wife (passim) and their two sons.
</item 4>

<item 5>
A Hidden Treasure
Hidden Treasure (Arabic: کنزاً مخفیاً‎ ‎ ) is a Hadith Qudsi that has a very prominent role in Islamic mysticism and Islamic philosophy.
</item 5>

<item 6>
Muhammad ibn Ali ibn Abdallah
Muhammad ibn Ali ibn Abdallah or Muhammad al-Imâm was the son of Ali ibn Abd Allah ibn al-Abbas and great-grandson of al-‘Abbas ibn ‘Abd al-Muttalib, the uncle
of the Islamic prophet, Muhammad.

 He was born in Humaima in Palestine, and was the progenitor of the Abbasid dynasty.
</item 6>

<item 7>
Eenasul Fateh
Eenasul Fateh (Bengali: ঈনাসুল ফাতেহ ; born 3 April 1959), also known by his stage name Aladin, is a Bangladeshi-British cultural practitioner, magician, live
artist and former international management consultant.
</item 7>

<item 8>
Antarah ibn Shaddad
Antarah ibn Shaddad (Arabic: عنترة بن شداد العبسي‎ ‎ , "ʿAntarah ibn Shaddād al-ʿAbsī";  525–608), also known as ʿAntar, was a pre-Islamic Arab knight and poet,
famous for both his poetry and his adventurous life.

 His chief poem forms part of the "Mu'allaqāt", the collection of seven "hanging odes" legendarily said to have been suspended in the Kaaba.

 The account of his life forms the basis of a long and extravagant romance.
</item 8>

<item 9>
Abd Allah Siraj
‘Abd Allāh ibn ‘Abd ar-Raḥman Sirāj (Arabic: عبد الله بن عبد الرحمن سراج‎ ‎ ) was an Arab politician and Islamic scholar who held various posts in the Kingdom
of Hejaz and later the Emirate of Transjordan, including the office of Prime Minister of both countries.

 Born in Mecca, he graduated from Madrasah as-Sawlatiyah and later al-Azhar University in Cairo.

 In 1907 he was appointed Mufti of the Hanafis in Mecca by Sharif Ali Abd Allah.

 He was elected to represent Mecca in the Ottoman parliament in 1908, though he resigned before he ever served.

 After Sharif Husayn declared independence from the Ottoman Empire in 1916, he appointed Siraj as Chief Justice and Deputy Prime Minister of the Hejaz
government.

 Siraj served as acting Prime Minister in lieu of Emir Ali until 1918.
</item 9>

<item 10>
Dawud Tai
Abu Solaiman Dawud ibn Nosair al-Ta’i, usually referred to as Dawud Tai, (died between 777 and 782) was a Islamic scholar and Sufi mystic.

 His disciples included many influential personalities of Islamic mysticism, e.g., Maruf Karkhi and Ahmad al-Buni.
</item 10>

<item 11>
Umar Ibn Abi Rabi'ah
'Umar ibn Abi Rabi'ah al-Makhzumi (November 644, Mecca – 712/719, Mecca, full name: Abū ’l-Khattāb Omar Ibn Abd Allah Ibn Abi Rabia Ibn al-Moghaira Ibn Abd
Allah Ibn Omar Ibn Makhzūm Ibn Yakaza Ibn Murra al-Makhzūmi) was an Arabic poet.

 He was born into a wealthy family of the Quraish tribe of Mecca, his father being Abd Allah and his mother Asmā bint Mukharriba.

 He was characterised by the biographer Ibn Khallikan as 'the best poet ever produced by the tribe of Koraish'.
</item 11>

<item 12>
Frances Liardet
Frances E. Liardet is a writer and translator of Arabic literature.

 She studied Creative Writing at the University of East Anglia.

 She has translated several book-length works, including two books by the modernist Egyptian writer Edwar al-Kharrat and one by Nobel Prize winner Naguib
Mahfouz.
</item 12>

<item 13>
Al-Mutanabbi
Abu at-Tayyib Ahmad bin Al-Husayn al-Mutanabbi al-Kindi (Arabic: أبو الطيب أحمد بن الحسين المتنبّي الكندي‎ , "Abū ṭ-Ṭayyib ʾAḥmad bin al-Ḥusayn al-Muṫanabbī
al-Kindī " ‎ ) (915 – 23 September 965 CE) was an Arab poet.

 He is considered as one of the greatest poets in the Arabic language and is the most prominent and most influential poet in the Arab world and much of his work
has been translated into over 20 languages worldwide.

 Much of his poetry revolves around praising the kings he visited during his lifetime.

 Some consider his 326 poems to be a great representation of his life story.

 He started writing poetry when he was nine years old.

 He is well known for his sharp intelligence and wittiness.

 Al-Mutanabbi had a great pride in himself through his poetry.
</item 13>

<item 14>
Abdal
Abdāl ("lit": substitutes, but which can also mean "generous" ["karīm"] and "noble" ["sharīf"]) is a term used in Islamic metaphysics and Islamic mysticism,
both Sunni and Shiite, to refer to a particularly important group of God's saints.

 In the tradition of Sunni Islam in particular, the concept attained an especially important position in the writings of the Sunni mystics and theologians,
whence it appears in the works of Sunni authorities as diverse as Abu Talib al-Makki (d. 956), Ali Hujwiri (d. 1072), Ibn Asakir (d. 1076), Khwaja Abdullah
Ansari (d. 1088), and Ibn Khaldun (d. 1406).
</item 14>

<item 15>
Abd Allah ibn al-Fadl
Little is known of his life, apart from what can be gleaned from manuscripts of his texts.

 He was a deacon and the grandson of a bishop.

 He received an excellent education in both Arabic and Greek, having studied Arabic grammar with the famous poet Abul ʿAla Al-Maʿarri.

 Several of his works and translations were commissioned by notables from Antioch and neighbouring cities in Muslim territory.
</item 15>

<item 16>
Ibn al-Khatib
Lisan ad-Din ibn al-Khatib (Born 16 November 1313, Loja– died 1374, Fes, Morocco) (Full name Muhammad ibn Abd Allah ibn Said ibn Ali ibn Ahmad al-Salmani) was a
Moroccan Arab polymath poet, writer, historian, philosopher, physician and politician from Emirate of Granada.

 Some of his poems decorate the walls of the Alhambra in Granada.
</item 16>

<item 17>
Ovamir Anjum
Ovamir Anjum is the Imam Khattab Chair of Islamic Studies at the Department of Philosophy, University of Toledo.

 He studies the connections between theology, ethics, politics, and law in classical and medieval Islam, with a subfocus on its comparisons with western
thought.

 Related fields of study include Islamic philosophy and Sufism.
</item 17>

<item 18>
Al-Mutanabbi
Al-Mutanabbi had a great pride in himself through his poetry.

 Among the topics he discussed were courage, the philosophy of life, and the description of battles.

 Many of his poems were and still are widely spread in today's Arab world and are considered to be proverbial.
</item 18>

<item 19>
Da'ud Abu al-Fadl
Da'ud Abu al-Fadl (1161–1242) was a Karaite Jewish physician who lived in the Ayyubid Egypt in the twelfth century CE.

 He born in Cairo in 1161 and died there about 1242.

 Having studied medicine under the Jewish physician Hibat Allah ibn Jami, and under Abu al-Fafa'il ibn Naqid, he became the court physician of the sultan
al-Malik al-'Adil Abu Bakr ibn Ayyub, the brother and successor of Saladin.

 He was also chief professor at the al-Nasiri Hospital at Cairo, where he had a great many pupils, among them being the historian ibn Abi Usaibiyyah.

 The latter declared that Abu al-Fadl was the most skillful physician of the time and that his success in curing the sick was miraculous.

 Abu al-Fadl was the author of an Arabic pharmacopoeia in twelve chapters, entitled "Aḳrabadhin", and treating chiefly of antidotes.
</item 19>

<item 20>
Shaykh Muhammad ibn Thaleb
Muhammad ibn Thalib ibn Abd Allah ibn Ni`mat Allah ibn Sadr ad-Din ibn Shaykh Baha' ad-Din ash-Shirazi (Arabic: محمد ابن طالب عبدالله ابن نعمات الله ابن صدر
الدين ابن شيخ بهاءالدين الشيرازي‎ ‎ ) was a 15th-century Persian physician from Shiraz, Iran.
</item 20>
=== END ITEM id=86fb951afc7e1502 ===

=== ITEM id=0522d44f145f7868 ===
Gold sentences and facts:
Sentence 0: William Dwight Schultz (born November 24, 1947) is an American actor and voice artist.
  Fact 0.0: William Dwight Schultz was born on November 24, 1947.
  Fact 0.1: William Dwight Schultz is an American actor.
  Fact 0.2: William Dwight Schultz is an American voice artist.
Sentence 1:  He is also well known in animation as the mad scientist Dr. Animo in the "Ben 10" series, Chef Mung Daal in the children's cartoon "Chowder", and Eddie the Squirrel in "CatDog".
  Fact 1.0: William Dwight Schultz is well known in animation as the mad scientist Dr. Animo in the "Ben 10" series.
  Fact 1.1: William Dwight Schultz is well known in animation as Chef Mung Daal in the children's cartoon "Chowder".
  Fact 1.2: William Dwight Schultz is well known in animation as Eddie the Squirrel in "CatDog".
Sentence 2: Chowder is an American animated television series created by C. H. Greenblatt for Cartoon Network.
  Fact 2.0: Chowder is an American animated television series.
  Fact 2.1: Chowder was created by C. H. Greenblatt.
  Fact 2.2: Chowder was created for Cartoon Network.

Retrieved items:
<item 1>
Harvey Beaks
Harvey Beaks is an American animated television series created by C.H. Greenblatt for Nickelodeon.

 The series premiered on March 28, 2015 following the 2015 Kids' Choice Awards.
</item 1>

<item 2>
List of Adventure Time episodes
"Adventure Time" is an American animated television series created by Pendleton Ward for Cartoon Network.

 The series follows the adventures of Finn (voiced by Jeremy Shada), a human boy, and his best friend and adoptive brother Jake (voiced by John DiMaggio), a dog
with magical powers to change shape and grow and shrink at will.

 Finn and Jake live in the post-apocalyptic Land of Ooo.

 Throughout the series, they interact with the show's other main characters: Princess Bubblegum (voiced by Hynden Walch), the sovereign of the Candy Kingdom;
the Ice King (voiced by Tom Kenny), a demented but largely misunderstood ice wizard; Marceline the Vampire Queen (voiced by Olivia Olson), a thousand-year-old
vampire and rock music enthusiast; Lumpy Space Princess (voiced by Ward), a melodramatic and immature princess made out of "irradiated stardust"; BMO (voiced by
Niki Yang), a sentient video game console-shaped robot that lives with Finn and Jake; and Flame Princess (voiced by Jessica DiCicco), a flame elemental and
ruler of the Fire Kingdom.
</item 2>

<item 3>
Dan Castellaneta
Daniel Louis Castellaneta ( ; born October 29, 1957) is an American actor, voice actor, comedian and screenwriter.

 Noted for his long-running role as Homer Simpson on the animated television series "The Simpsons", he also voices many other characters for the show, including
Abraham "Grampa" Simpson, Barney Gumble, Krusty the Clown, Sideshow Mel, Groundskeeper Willie, Mayor Quimby and Hans Moleman.
</item 3>

<item 4>
List of Harvey Beaks episodes
"Harvey Beaks" is an American animated television series created by C. H. Greenblatt for Nickelodeon that first aired on March 28, 2015.
</item 4>

<item 5>
Band Geeks
"Band Geeks" is the second part of the 15th episode of the second season, and the second half of the 35th episode overall, of the American animated television
program "SpongeBob SquarePants".

 It originally aired on Nickelodeon in the United States on September 7, 2001.

 It was written by C. H. Greenblatt, Aaron Springer, and Merriwether Williams, and the animation was directed by Frank Weiss.

 Springer served as storyboard director, and Greenblatt served as storyboard artist.

 The song "Sweet Victory" by David Glen Eisley was featured in the episode and was later released on the album "" in 2005.
</item 5>

<item 6>
John DiMaggio
John William DiMaggio (born September 4, 1968) is an American voice actor and comedian, known for his gruff voice and for his work as Bender from the television
show "Futurama", Jake the Dog on "Adventure Time", and Marcus Fenix in the hit Xbox video game "Gears Of War".

 Other voice-over roles of his include Dr. Drakken and Motor Ed on "Kim Possible", Brother Blood on "Teen Titans", Aquaman in "", Rico in "The Penguins of
Madagascar", and Ogre In "", Niblet on "Pound Puppies", the Scotsman on "Samurai Jack", and Shnitzel on "Chowder".
</item 6>

<item 7>
List of Invader Zim characters
"Invader Zim" is an American animated television series created by Jhonen Vasquez and originally aired on Nickelodeon.

 The recurring cast includes voice actors Richard Steven Horvitz, Rodger Bumpass, Kevin McDonald ("The Kids in the Hall") and John de Lancie ("").

 Vasquez voices parts in the show.

 The show was cancelled early in its run and some episodes were unfinished.

 The show ran for two seasons before its cancellation.
</item 7>

<item 8>
Rodger Bumpass
Rodger Bumpass (born November 20, 1951) is an American actor and voice actor.

 He is best known for his long-running role as Squidward Tentacles on the American animated television series "SpongeBob SquarePants".

 He voices many other characters on the show, including Dr. Forrest and various anchovies.

 He also voiced The Chief in the animated series "Where on Earth Is Carmen Sandiego?

", and Mr. Besser, the school principal in the animated series "The Kids from Room 402".

 Bumpass has many other credits in animated films, animated television series, and video games.
</item 8>

<item 9>
Alan Young
Alan Young (born Angus Young; November 19, 1919 – May 19, 2016) was a British-born Canadian-American actor, voice actor, comedian and radio and television
host/personality who "TV Guide" called "The Charlie Chaplin of Television".

 He was best known for his role as naive Wilbur Post in the television comedy series "Mister Ed" (1961–1966).

 Young was also the voice of Disney's Scrooge McDuck for over thirty years, first in the Academy Award-nominated short film "Mickey's Christmas Carol" (1983)
and in various other films, TV series and video games until his death.

 During the 1940s and 1950s, he starred in his own variety/comedy sketch shows "The Alan Young Show" on radio and television, the latter gaining him two Emmy
Awards in 1951.

 He also appeared in a number of feature films, starting from 1946, including the 1960 film "The Time Machine" and from the 1980s gaining a new generation of
viewers appearing in numerous Walt Disney Productions films as both an actor and voice actor.
</item 9>

<item 10>
Dwight Schultz
William Dwight Schultz (born November 24, 1947) is an American actor and voice artist.

 He is known for his roles as Captain "Howling Mad" Murdock on the 1980s action series "The A-Team", and as Reginald Barclay in "", "" and the film "".

 He is also well known in animation as the mad scientist Dr. Animo in the "Ben 10" series, Chef Mung Daal in the children's cartoon "Chowder", and Eddie the
Squirrel in "CatDog".
</item 10>

<item 11>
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
</item 11>

<item 12>
Chowder (TV series)
Chowder is an American animated television series created by C. H. Greenblatt for Cartoon Network.

 The series follows an aspiring young child named Chowder and his day-to-day adventures as an apprentice in Chef Mung Daal's catering company.

 Although he means well, Chowder often finds himself in predicaments due to his perpetual appetite and his nature as a scatterbrain.

 It is animated with both traditional animation as well as short stop motion and puppet sequences that are inter-cut into the episodes, and that run over the
end credits.

 Stop motion sequences are produced by Screen Novelties.

 It is also the first Cartoon Network original series to premiere during Stuart Snyder's tenure as Jim Samples had resigned months before the series premiere.
</item 12>

<item 13>
Townsend Coleman
Townsend Putnam Coleman III (born May 28, 1954) is an American voice actor who performed in many animated series and TV commercials beginning in the early
1980s.

 Among his most notable roles are Michaelangelo from "Teenage Mutant Ninja Turtles", Wayne Gretzky on "ProStars" and the title character in "Where's Waldo?

" and the eponymous "The Tick" and he also did additional voices in "Dexter's Laboratory", "The Powerpuff Girls", "Adventure Time", "Animaniacs", "The Buzz on
Maggie", "Camp Lazlo", "CatDog", "Catscratch", "Danny Phantom", "Dave the Barbarian", "", "The Fairly OddParents", "Foster's Home for Imaginary Friends",
"Gravity Falls", "Hi Hi Puffy AmiYumi", "", "The Loud House", "The Mighty B!

", "My Life As A Teenage Robot" and "The Replacements" and he also did the voice of Knotty in "" (1992) and he also did additional voices in films "Fantasia
2000" (1999) and "Sing" (2016)
</item 13>

<item 14>
The Padlock
The role of Mungo was, again, played by a white actor.

 Opera Theatre of Chicago have recently revived the piece (2007?)

 where, it would seem, the role of Mungo was changed to that of an Irish servant.
</item 14>

<item 15>
Adventure Time
Adventure Time is an American animated television series created by Pendleton Ward for Cartoon Network.

 It follows the adventures of a boy named Finn (voiced by Jeremy Shada) and his best friend and adoptive brother Jake (John DiMaggio)— a dog with the magical
power to change shape and size at will.

 Finn and Jake live in the post-apocalyptic Land of Ooo, where they interact with Princess Bubblegum (Hynden Walch), the Ice King (Tom Kenny), Marceline the
Vampire Queen (Olivia Olson), BMO (Niki Yang), and others.

 The series is based on a 2007 short produced for Nicktoons and Frederator Studios' animation incubator series "Random!

 Cartoons".

 After the short became a viral hit on the Internet, Cartoon Network commissioned a full-length series, which previewed on March 11, 2010, and officially
premiered on April 5, 2010.
</item 15>

<item 16>
The Return of Chef
"The Return of Chef" is the first episode in the tenth season of the American animated television series "South Park".

 The 140th episode of the series overall, it first aired on Comedy Central in the United States on March 22, 2006.

 The episode was the first after the departure of actor Isaac Hayes, who voiced the character Chef.

 Hayes, a Scientologist, left after a falling-out with the creators over their treatment of Scientology in the previous season's episode "Trapped in the
Closet".

 Scientology has been accused of using brainwashing techniques, and the episode portrays Chef as having been brainwashed.
</item 16>

<item 17>
The Itchy &amp; Scratchy Show
(voiced by Alex Rocco, and, later, Hank Azaria), who runs the studio and produces the show.
</item 17>

<item 18>
Underdog (film)
Underdog is a 2007 American family superhero comedy film based on the 1960s cartoon series of the same name.

 Directed by Frederik Du Chau and written by Joe Piscatella, Adam Rifkin, and Craig A. Williams, the film stars Jim Belushi, Peter Dinklage, John Slattery, and
Patrick Warburton with the voice talents of Jason Lee, Amy Adams, and Brad Garrett.

 Unlike the TV series, the Underdog character is portrayed as a regular dog rather than an anthropomorphic one.

 Underdog, voiced by Jason Lee, was played by a lemon beagle named Leo sporting a red sweater and a blue cape.

 The film grossed $65.3 million worldwide.
</item 18>

<item 19>
Farmer Al Falfa
Farmer Al Falfa (also known as Farmer Alfalfa), the quintessential grizzly old farmer type, is an animated cartoon character created by American cartoonist Paul
Terry.

 He first appeared in "Down On the Phoney Farm" (1915), a short Terry cartoon distributed by the Thanhouser Company.

 Next came a series of shorts produced by Terry for Bray Studios, starting with "Farmer Al Falfa's Cat-Tastrophe" (1916).
</item 19>

<item 20>
Kelly Metzger
Kelly Metzger is a Canadian voice and theater actress, born in Edmonton and based in Vancouver, British Columbia.

 After making her debut in the title role of "Anne of Green Gables", she performed on the stage with several Vancouver based theatrical companies.

 After this, she began a career in voice acting.

 Among her more noted voice acting roles are the English voice of Sayu Yagami in the anime series based on the "Death Note" manga, the character of Buttercup in
"Powerpuff Girls Z", the voice of Spitfire in "" (excluding the episode "Sonic Rainboom", where she was voiced by Nicole Oliver), the voice of Nya in the
Cartoon Network series "", and the voice of Sugar Sprinkles and Kora Dixon in "Littlest Pet Shop".

 She also voiced Makena in "".

 Metzger also does the singing voice of the character Gloriosa Daisy in the 2016 film "".
</item 20>
=== END ITEM id=0522d44f145f7868 ===

=== ITEM id=b0d9ec4ce35b8443 ===
Gold sentences and facts:
Sentence 0:  In return, William made Copsi earl of Northumbria and sent him back to York.
  Fact 0.0: William made Copsi earl of Northumbria in return.
  Fact 0.1: William sent Copsi back to York.
Sentence 1: York ( ) is a historic walled city at the confluence of the rivers Ouse and Foss in North Yorkshire, England.
  Fact 1.0: York is a historic walled city.
  Fact 1.1: York is at the confluence of the rivers Ouse and Foss.
  Fact 1.2: York is in North Yorkshire, England.

Retrieved items:
<item 1>
Copsi
Osulf, however, only ruled as earl until that autumn, when he was killed by an outlaw he was tracking.
</item 1>

<item 2>
York Minster Police
York Minster Police is a small, specialised cathedral constabulary responsible for policing York Minster in York, United Kingdom.
</item 2>

<item 3>
Doughty Street
Doughty Street is a broad tree lined street in the Holborn district of the London Borough of Camden.

 The southern part is a continuation of the short John Street, which comes off Theobald's Road.

 The northern part crosses Guilford Street and ends at Mecklenburgh Square.

 The street is named after a landlord of the area at the time it was built, Henry Doughty.
</item 3>

<item 4>
Earl of Norbury
This son also succeeded Lord Norbury himself on his death in 1831 as 2nd Baron Norbury, whilst his younger brother Daniel succeeded to the viscountcy and
earldom according to the special remainder.

 In 1832, the second Earl also succeeded his elder brother in the two baronies.

 He had already in 1825 assumed the additional surname of Graham by Royal licence.
</item 4>

<item 5>
Forests of Mara and Mondrem
The Forests of Mara and Mondrem were adjacent medieval forests in Cheshire, England, which in the 11th century extended to over 60 sqmi , stretching from the
Mersey in the north almost to Nantwich in the south, and from the Gowy in the west to the Weaver in the east.

 Mara and Mondrem were a hunting forest of the Norman Earls of Chester, established soon after 1071 by the first earl, Hugh d'Avranches.

 They might earlier have been an Anglo-Saxon hunting forest.

 Game included wild boar, and red, fallow and roe deer.
</item 5>

<item 6>
Two Rivers Press
Two Rivers Press is an independent publishing house, based in the English town of Reading.

 Two Rivers Press was founded in 1994 by Peter Hay (1951–2003), a local artist.

 Its name reflects his enthusiasm for the town and its two rivers, the Kennet and the Thames, and its intention to explore "the place where art and history
meet".

 The name also gives a clue to the origins of the company in the, ultimately successful, opposition to Reading's proposed "Cross-Town Route", a road scheme that
would have seriously impacted the point at which the two rivers meet.
</item 6>

<item 7>
Bishop of Ely
The Bishop of Ely is the ordinary of the Church of England Diocese of Ely in the Province of Canterbury.

 The diocese roughly covers the county of Cambridgeshire (with the exception of the Soke of Peterborough), together with a section of north-west Norfolk and has
its episcopal see in the City of Ely, Cambridgeshire, where the seat is located at the Cathedral Church of the Holy Trinity.

 The current bishop is Stephen Conway, who signs "+Stephen Elien:" (abbreviation of the Latin adjective "Eliensis", meaning "of Ely").

 The diocesan bishops now reside in Bishop's House, Ely, the former cathedral deanery.

 Conway became Bishop of Ely in 2010, translated from the Diocese of Salisbury where he was Bishop suffragan of Ramsbury.
</item 7>

<item 8>
Two Rivers Light
The Two Rivers Light (also known as the Two Rivers North Pierhead Light) is a lighthouse formerly located at the harbor entrance to Two Rivers, Wisconsin.

 It is now located in a museum in the city.
</item 8>

<item 9>
York
York ( ) is a historic walled city at the confluence of the rivers Ouse and Foss in North Yorkshire, England.

 The municipality is the traditional county town of the historic county of Yorkshire to which it gives its name.

 The city has a rich heritage and has provided the backdrop to major political events in England throughout much of its two millennia of existence.

 The city offers a wealth of historic attractions, of which York Minster is the most prominent, and a variety of cultural and sporting activities making it a
popular tourist destination for millions.
</item 9>

<item 10>
Colne
Colne is a town and civil parish in Lancashire, England, six miles north-east of Burnley, 25 miles east of Preston, 25 miles north of Manchester and 30 miles
west of Leeds.

 It is a market town and the cross allowing a market to be held there dates to the 15th century.

 The cross was originally in the Parish Church yard, but has been relocated in Market St, the main road through the town centre.
</item 10>

<item 11>
Two Rivers (Red River of the North)
The Two Rivers is a 7.0 mi river in Kittson County, northwestern Minnesota, in the United States.

 Formed by the North Branch of the Two Rivers and the South Branch of the Two Rivers, it is a tributary of the Red River of the North, with its outflow
traveling north through Lake Winnipeg and the Nelson River to Hudson Bay.
</item 11>

<item 12>
Augustine of Canterbury
Augustine of Canterbury (born first third of the 6th century – died probably 26 May 604) was a Catholic Benedictine monk who became the first Archbishop of
Canterbury in the year 597.

 He is considered the "Apostle to the English" and a founder of the Catholic Church in England.
</item 12>

<item 13>
Earl of Norbury
Earl of Norbury, in the County of Tipperary, is a title in the Peerage of Ireland.

 It was created in 1827, along with the title Viscount Glandine, of Glandine in the King's County, for the Irish politician and judge John Toler, 1st Baron
Norbury, upon his retirement as Chief Justice of the Common Pleas in Ireland.

 The titles were created with special remainder to his second son, Hector, as his eldest son, Daniel, was then considered mentally unwell.

 Lord Norbury had already been created Baron Norbury, of Ballycrenode in the County of Tipperary, in the Peerage of Ireland in 1800, with remainder to the heirs
male of his body.

 Moreover, his wife, Grace Toler (née Graham), had been created Baroness Norwood, of Knockalton in the County of Tipperary, in the Peerage of Ireland in 1797,
with remainder to the heirs male of her body.

 By the time Lord Norbury was raised to the Earldom, his wife had died and their eldest son had succeeded her as 2nd Baron Norwood.
</item 13>

<item 14>
St Chad's College, Durham
St Chad's College is a recognised (independent) college of Durham University in England, founded in 1904 as an Anglican hall for the training of Church of
England clergy.

 The main part of the college is located on the Bailey, occupying nine historic buildings at the east end of Durham Cathedral.

 It neighbours Hatfield College to its north, while St John's College and St Cuthbert's Society are to its south.

 The college is named after St Chad of Mercia, a 7th-century bishop.
</item 14>

<item 15>
Tripartite Indenture
The Tripartite Indenture was an agreement made in February 1405 between Owain Glyndŵr, Edmund Mortimer, and Henry Percy, 1st Earl of Northumberland, agreeing to
divide England and Wales up between them at the expense of Henry IV.

 Glyndŵr was to be given Wales, and a substantial part of the west of England, including the English portions of the Welsh Marches.

 Northumberland was to have received the north, as well as Northamptonshire, Norfolk, Warwickshire, and Leicestershire.

 The Mortimers were to have received the rest of southern England.
</item 15>

<item 16>
Copsi
Copsi (or Copsig; Old English: "Cōpsige" ) [died 1067] was a Northumbrian magnate in late Anglo-Saxon England.

 He was a supporter of Tostig, and was exiled along with him in 1065.

 Copsi soon fled to Orkney (then a part of Norway).

 The next year (1066), he joined Tostig at Sandwich, in Kent, with 17 ships.

 Copsi survived Tostig's defeat at Stamford Bridge, and when William the Conqueror prevailed at Hastings he travelled, in March 1067, to pay William homage at
Barking (where William was staying while his tower was being constructed in London).

 In return, William made Copsi earl of Northumbria and sent him back to York.

 Copsi's rule lasted a mere five weeks, at which time he was murdered by Osulf, son of Eadulf III of the ancient Bernician family which had historically
governed the area from Bamburgh, at Newburn-upon-Tyne.
</item 16>

<item 17>
Earl Cowper
He represented Hertford in Parliament.

 He was succeeded by his eldest son, the aforementioned William Cowper, the third Baronet, who was elevated to the peerage as Baron Cowper in 1706 and made Earl
Cowper in 1718.

 In 1706 Lord Cowper married as his second wife Mary Clavering, daughter of John Clavering, of Chopwell, County Durham.
</item 17>

<item 18>
Paul Burbridge
John Paul Burbridge was the Dean of Norwich in the latter part of the 20th century (1983-1995).

 Born on 21 May 1932, he was educated at The King's School, Canterbury and King's College, Cambridge, New College, Oxford, and Wells Theological College.

 After National Service with the Royal Artillery, he was ordained to a curacy at Eastbourne Parish Church in 1959.

 In 1962 he was appointed vicar choral and chamberlain at York Minster.

 He was appointed residentiary canon precentor at York Minster in 1966.

 In 1976 he was appointed Archdeacon of Richmond and canon residentiary at Ripon Cathedral, a post he held until his appointment as Dean of Norwich in 1983
(F.S.A).
</item 18>

<item 19>
Lichfield Cathedral
Lichfield Cathedral is situated in Lichfield, Staffordshire, England.

 It is the only medieval English cathedral with three spires.

 The Diocese of Lichfield covers all of Staffordshire, much of Shropshire and part of the Black Country and West Midlands.

 The 99th and current Bishop of Lichfield is Michael Ipgrave who was appointed on 10 June 2016.
</item 19>

<item 20>
Earl Cowper
Earl Cowper (pronounced "Cooper") was a title in the Peerage of Great Britain.

 It was created in 1718 by George I for William Cowper, 1st Baron Cowper, his first Lord Chancellor, with remainder in default of male issue of his own to his
younger brother, Spencer Cowper.

 Cowper had already been created Baron Cowper of Wingham in the County of Kent, in the Peerage of England on 14 December 1706, with normal remainder to the
heirs male of his body, and was made Viscount Fordwich, in the County of Kent, at the same time as he was given the earldom, also Peerage of Great Britain and
with similar remainder.

 He was the great-grandson of William Cowper, who was created a Baronet, of Ratling Court in the County of Kent, in the Baronetage of England on 4 March 1642.

 The latter was succeeded by his grandson, the second Baronet.

 He represented Hertford in Parliament.
</item 20>
=== END ITEM id=b0d9ec4ce35b8443 ===
