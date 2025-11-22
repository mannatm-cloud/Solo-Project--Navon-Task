#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This experiment was created using PsychoPy3 Experiment Builder (v2025.1.1),
    on November 21, 2025, at 21:12
If you publish work using this script the most relevant publication is:

    Peirce J, Gray JR, Simpson S, MacAskill M, Höchenberger R, Sogo H, Kastman E, Lindeløv JK. (2019) 
        PsychoPy2: Experiments in behavior made easy Behav Res 51: 195. 
        https://doi.org/10.3758/s13428-018-01193-y

"""

# --- Import packages ---
from psychopy import locale_setup
from psychopy import prefs
from psychopy import plugins
plugins.activatePlugins()
prefs.hardware['audioLib'] = 'ptb'
from psychopy import sound, gui, visual, core, data, event, logging, clock, colors, layout, hardware
from psychopy.tools import environmenttools
from psychopy.constants import (
    NOT_STARTED, STARTED, PLAYING, PAUSED, STOPPED, STOPPING, FINISHED, PRESSED, 
    RELEASED, FOREVER, priority
)

import numpy as np  # whole numpy lib is available, prepend 'np.'
from numpy import (sin, cos, tan, log, log10, pi, average,
                   sqrt, std, deg2rad, rad2deg, linspace, asarray)
from numpy.random import random, randint, normal, shuffle, choice as randchoice
import os  # handy system and path functions
import sys  # to get file system encoding

from psychopy.hardware import keyboard

# --- Setup global variables (available in all functions) ---
# create a device manager to handle hardware (keyboards, mice, mirophones, speakers, etc.)
deviceManager = hardware.DeviceManager()
# ensure that relative paths start from the same directory as this script
_thisDir = os.path.dirname(os.path.abspath(__file__))
# store info about the experiment session
psychopyVersion = '2025.1.1'
expName = 'Navon Task 1'  # from the Builder filename that created this script
expVersion = ''
# a list of functions to run when the experiment ends (starts off blank)
runAtExit = []
# information about this experiment
expInfo = {
    'participant': f"{randint(0, 999999):06.0f}",
    'session': '001',
    'date|hid': data.getDateStr(),
    'expName|hid': expName,
    'expVersion|hid': expVersion,
    'psychopyVersion|hid': psychopyVersion,
}

# --- Define some variables which will change depending on pilot mode ---
'''
To run in pilot mode, either use the run/pilot toggle in Builder, Coder and Runner, 
or run the experiment with `--pilot` as an argument. To change what pilot 
#mode does, check out the 'Pilot mode' tab in preferences.
'''
# work out from system args whether we are running in pilot mode
PILOTING = core.setPilotModeFromArgs()
# start off with values from experiment settings
_fullScr = True
_winSize = [1536, 864]
# if in pilot mode, apply overrides according to preferences
if PILOTING:
    # force windowed mode
    if prefs.piloting['forceWindowed']:
        _fullScr = False
        # set window size
        _winSize = prefs.piloting['forcedWindowSize']
    # replace default participant ID
    if prefs.piloting['replaceParticipantID']:
        expInfo['participant'] = 'pilot'

def showExpInfoDlg(expInfo):
    """
    Show participant info dialog.
    Parameters
    ==========
    expInfo : dict
        Information about this experiment.
    
    Returns
    ==========
    dict
        Information about this experiment.
    """
    # show participant info dialog
    dlg = gui.DlgFromDict(
        dictionary=expInfo, sortKeys=False, title=expName, alwaysOnTop=True
    )
    if dlg.OK == False:
        core.quit()  # user pressed cancel
    # return expInfo
    return expInfo


def setupData(expInfo, dataDir=None):
    """
    Make an ExperimentHandler to handle trials and saving.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    dataDir : Path, str or None
        Folder to save the data to, leave as None to create a folder in the current directory.    
    Returns
    ==========
    psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    # remove dialog-specific syntax from expInfo
    for key, val in expInfo.copy().items():
        newKey, _ = data.utils.parsePipeSyntax(key)
        expInfo[newKey] = expInfo.pop(key)
    
    # data file name stem = absolute path + name; later add .psyexp, .csv, .log, etc
    if dataDir is None:
        dataDir = _thisDir
    filename = u'data/%s_%s_%s' % (expInfo['participant'], expName, expInfo['date'])
    # make sure filename is relative to dataDir
    if os.path.isabs(filename):
        dataDir = os.path.commonprefix([dataDir, filename])
        filename = os.path.relpath(filename, dataDir)
    
    # an ExperimentHandler isn't essential but helps with data saving
    thisExp = data.ExperimentHandler(
        name=expName, version=expVersion,
        extraInfo=expInfo, runtimeInfo=None,
        originPath='C:\\Users\\Admin\\OneDrive\\Documents\\Lab310\\Navon Task Solo Project\\Navon Task 1_lastrun.py',
        savePickle=True, saveWideText=True,
        dataFileName=dataDir + os.sep + filename, sortColumns='time'
    )
    thisExp.setPriority('thisRow.t', priority.CRITICAL)
    thisExp.setPriority('expName', priority.LOW)
    # return experiment handler
    return thisExp


def setupLogging(filename):
    """
    Setup a log file and tell it what level to log at.
    
    Parameters
    ==========
    filename : str or pathlib.Path
        Filename to save log file and data files as, doesn't need an extension.
    
    Returns
    ==========
    psychopy.logging.LogFile
        Text stream to receive inputs from the logging system.
    """
    # set how much information should be printed to the console / app
    if PILOTING:
        logging.console.setLevel(
            prefs.piloting['pilotConsoleLoggingLevel']
        )
    else:
        logging.console.setLevel('warning')
    # save a log file for detail verbose info
    logFile = logging.LogFile(filename+'.log')
    if PILOTING:
        logFile.setLevel(
            prefs.piloting['pilotLoggingLevel']
        )
    else:
        logFile.setLevel(
            logging.getLevel('info')
        )
    
    return logFile


def setupWindow(expInfo=None, win=None):
    """
    Setup the Window
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    win : psychopy.visual.Window
        Window to setup - leave as None to create a new window.
    
    Returns
    ==========
    psychopy.visual.Window
        Window in which to run this experiment.
    """
    if PILOTING:
        logging.debug('Fullscreen settings ignored as running in pilot mode.')
    
    if win is None:
        # if not given a window to setup, make one
        win = visual.Window(
            size=_winSize, fullscr=_fullScr, screen=0,
            winType='pyglet', allowGUI=True, allowStencil=False,
            monitor='testMonitor', color=[1.0000, 1.0000, 1.0000], colorSpace='rgb',
            backgroundImage='', backgroundFit='none',
            blendMode='avg', useFBO=True,
            units='height',
            checkTiming=False  # we're going to do this ourselves in a moment
        )
    else:
        # if we have a window, just set the attributes which are safe to set
        win.color = [1.0000, 1.0000, 1.0000]
        win.colorSpace = 'rgb'
        win.backgroundImage = ''
        win.backgroundFit = 'none'
        win.units = 'height'
    if expInfo is not None:
        # get/measure frame rate if not already in expInfo
        if win._monitorFrameRate is None:
            win._monitorFrameRate = win.getActualFrameRate(infoMsg='Attempting to measure frame rate of screen, please wait...')
        expInfo['frameRate'] = win._monitorFrameRate
    win.hideMessage()
    if PILOTING:
        # show a visual indicator if we're in piloting mode
        if prefs.piloting['showPilotingIndicator']:
            win.showPilotingIndicator()
        # always show the mouse in piloting mode
        if prefs.piloting['forceMouseVisible']:
            win.mouseVisible = True
    
    return win


def setupDevices(expInfo, thisExp, win):
    """
    Setup whatever devices are available (mouse, keyboard, speaker, eyetracker, etc.) and add them to 
    the device manager (deviceManager)
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window in which to run this experiment.
    Returns
    ==========
    bool
        True if completed successfully.
    """
    # --- Setup input devices ---
    ioConfig = {}
    ioSession = ioServer = eyetracker = None
    
    # store ioServer object in the device manager
    deviceManager.ioServer = ioServer
    
    # create a default keyboard (e.g. to check for escape)
    if deviceManager.getDevice('defaultKeyboard') is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='ptb'
        )
    if deviceManager.getDevice('key_instructions') is None:
        # initialise key_instructions
        key_instructions = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_instructions',
        )
    if deviceManager.getDevice('mood_intro_key_2') is None:
        # initialise mood_intro_key_2
        mood_intro_key_2 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='mood_intro_key_2',
        )
    if deviceManager.getDevice('key_resp_5') is None:
        # initialise key_resp_5
        key_resp_5 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_5',
        )
    if deviceManager.getDevice('key_resp_6') is None:
        # initialise key_resp_6
        key_resp_6 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_6',
        )
    if deviceManager.getDevice('key_resp_7') is None:
        # initialise key_resp_7
        key_resp_7 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_7',
        )
    if deviceManager.getDevice('key_instructions_2') is None:
        # initialise key_instructions_2
        key_instructions_2 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_instructions_2',
        )
    if deviceManager.getDevice('key_resp') is None:
        # initialise key_resp
        key_resp = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp',
        )
    if deviceManager.getDevice('mood_intro_key') is None:
        # initialise mood_intro_key
        mood_intro_key = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='mood_intro_key',
        )
    if deviceManager.getDevice('key_resp_2') is None:
        # initialise key_resp_2
        key_resp_2 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_2',
        )
    if deviceManager.getDevice('key_resp_3') is None:
        # initialise key_resp_3
        key_resp_3 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_3',
        )
    if deviceManager.getDevice('key_resp_4') is None:
        # initialise key_resp_4
        key_resp_4 = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='key_resp_4',
        )
    if deviceManager.getDevice('end_key_resp') is None:
        # initialise end_key_resp
        end_key_resp = deviceManager.addDevice(
            deviceClass='keyboard',
            deviceName='end_key_resp',
        )
    # return True if completed successfully
    return True

def pauseExperiment(thisExp, win=None, timers=[], currentRoutine=None):
    """
    Pause this experiment, preventing the flow from advancing to the next routine until resumed.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    timers : list, tuple
        List of timers to reset once pausing is finished.
    currentRoutine : psychopy.data.Routine
        Current Routine we are in at time of pausing, if any. This object tells PsychoPy what Components to pause/play/dispatch.
    """
    # if we are not paused, do nothing
    if thisExp.status != PAUSED:
        return
    
    # start a timer to figure out how long we're paused for
    pauseTimer = core.Clock()
    # pause any playback components
    if currentRoutine is not None:
        for comp in currentRoutine.getPlaybackComponents():
            comp.pause()
    # make sure we have a keyboard
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        defaultKeyboard = deviceManager.addKeyboard(
            deviceClass='keyboard',
            deviceName='defaultKeyboard',
            backend='PsychToolbox',
        )
    # run a while loop while we wait to unpause
    while thisExp.status == PAUSED:
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=['escape']):
            endExperiment(thisExp, win=win)
        # dispatch messages on response components
        if currentRoutine is not None:
            for comp in currentRoutine.getDispatchComponents():
                comp.device.dispatchMessages()
        # sleep 1ms so other threads can execute
        clock.time.sleep(0.001)
    # if stop was requested while paused, quit
    if thisExp.status == FINISHED:
        endExperiment(thisExp, win=win)
    # resume any playback components
    if currentRoutine is not None:
        for comp in currentRoutine.getPlaybackComponents():
            comp.play()
    # reset any timers
    for timer in timers:
        timer.addTime(-pauseTimer.getTime())


def run(expInfo, thisExp, win, globalClock=None, thisSession=None):
    """
    Run the experiment flow.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    psychopy.visual.Window
        Window in which to run this experiment.
    globalClock : psychopy.core.clock.Clock or None
        Clock to get global time from - supply None to make a new one.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    # mark experiment as started
    thisExp.status = STARTED
    # make sure window is set to foreground to prevent losing focus
    win.winHandle.activate()
    # make sure variables created by exec are available globally
    exec = environmenttools.setExecEnvironment(globals())
    # get device handles from dict of input devices
    ioServer = deviceManager.ioServer
    # get/create a default keyboard (e.g. to check for escape)
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='PsychToolbox'
        )
    eyetracker = deviceManager.getDevice('eyetracker')
    # make sure we're running in the directory for this experiment
    os.chdir(_thisDir)
    # get filename from ExperimentHandler for convenience
    filename = thisExp.dataFileName
    frameTolerance = 0.001  # how close to onset before 'same' frame
    endExpNow = False  # flag for 'escape' or other condition => quit the exp
    # get frame duration from frame rate in expInfo
    if 'frameRate' in expInfo and expInfo['frameRate'] is not None:
        frameDur = 1.0 / round(expInfo['frameRate'])
    else:
        frameDur = 1.0 / 60.0  # could not measure, so guess
    
    # Start Code - component code to be run after the window creation
    
    # --- Initialize components for Routine "instructions" ---
    text = visual.TextStim(win=win, name='text',
        text='Welcome to the experiment!\n\nIn this study, you will first rate your current mood using a few sliders.\nAfter that, you will complete a letter-identification task.\nFinally, you will rate your mood again.\n\nPlease read each question carefully and respond as honestly as possible.\n\nPress SPACE to begin the first mood rating.\n',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_instructions = keyboard.Keyboard(deviceName='key_instructions')
    
    # --- Initialize components for Routine "pre_mood_intro" ---
    mood_intro_text_2 = visual.TextStim(win=win, name='mood_intro_text_2',
        text='Please rate how you feel right now using the next few sliders.\nPress SPACE to continue.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    mood_intro_key_2 = keyboard.Keyboard(deviceName='mood_intro_key_2')
    
    # --- Initialize components for Routine "pre_happy_rating" ---
    happy_text_2 = visual.TextStim(win=win, name='happy_text_2',
        text='How happy do you feel right now?',
        font='Arial',
        pos=(0, 0.25), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    happy_slider_2 = visual.Slider(win=win, name='happy_slider_2',
        startValue=None, size=(1.2, 0.1), pos=(0, 0.1), units=win.units,
        labels=["Not at All", "Extremely"], ticks=(1, 2, 3, 4, 5, 6, 7), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor=[-1.0000, -1.0000, -1.0000], markerColor='Red', lineColor=[-1.0000, -1.0000, -1.0000], colorSpace='rgb',
        font='Noto Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=-1, readOnly=False)
    space_text_4 = visual.TextStim(win=win, name='space_text_4',
        text='Press SPACE when you have selected your answer.\n',
        font='Arial',
        pos=(0, -0.35), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    key_resp_5 = keyboard.Keyboard(deviceName='key_resp_5')
    
    # --- Initialize components for Routine "pre_calm_rating" ---
    calm_text = visual.TextStim(win=win, name='calm_text',
        text='How calm do you feel right now?',
        font='Arial',
        pos=(0, 0.25), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    calm_slider = visual.Slider(win=win, name='calm_slider',
        startValue=None, size=(1.2, 0.1), pos=(0, 0.1), units=win.units,
        labels=["Not at All", "Extremely"], ticks=(1, 2, 3, 4, 5, 6, 7), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor=[-1.0000, -1.0000, -1.0000], markerColor='Red', lineColor=[-1.0000, -1.0000, -1.0000], colorSpace='rgb',
        font='Noto Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=-1, readOnly=False)
    space_text_5 = visual.TextStim(win=win, name='space_text_5',
        text='Press SPACE when you have selected your answer.\n',
        font='Arial',
        pos=(0, -0.35), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    key_resp_6 = keyboard.Keyboard(deviceName='key_resp_6')
    
    # --- Initialize components for Routine "pre_alert_rating" ---
    alert_text = visual.TextStim(win=win, name='alert_text',
        text='How alert do you feel right now?',
        font='Arial',
        pos=(0, 0.25), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    alert_slider = visual.Slider(win=win, name='alert_slider',
        startValue=None, size=(1.2, 0.1), pos=(0, 0.1), units=win.units,
        labels=["Not at All", "Extremely"], ticks=(1, 2, 3, 4, 5, 6, 7), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor=[-1.0000, -1.0000, -1.0000], markerColor='Red', lineColor=[-1.0000, -1.0000, -1.0000], colorSpace='rgb',
        font='Noto Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=-1, readOnly=False)
    space_text_6 = visual.TextStim(win=win, name='space_text_6',
        text='Press SPACE when you have selected your answer.\n',
        font='Arial',
        pos=(0, -0.35), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    key_resp_7 = keyboard.Keyboard(deviceName='key_resp_7')
    
    # --- Initialize components for Routine "task_instructions" ---
    text_2 = visual.TextStim(win=win, name='text_2',
        text='Next, you will see large letters made up of smaller letters.\nYour task is to identify whether the target letter is H or S.\n\nPress:\nH – if the target letter is H\nS – if the target letter is S\n\nTry to respond as quickly and accurately as you can.\n\nPress SPACE to begin the task.\n',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_instructions_2 = keyboard.Keyboard(deviceName='key_instructions_2')
    
    # --- Initialize components for Routine "trial" ---
    key_resp = keyboard.Keyboard(deviceName='key_resp')
    navon_image = visual.ImageStim(
        win=win,
        name='navon_image', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(0.6, 0.6),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    
    # --- Initialize components for Routine "mood_intro" ---
    mood_intro_text = visual.TextStim(win=win, name='mood_intro_text',
        text='Please rate how you feel right now using the next few sliders.\nPress SPACE to continue.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    mood_intro_key = keyboard.Keyboard(deviceName='mood_intro_key')
    
    # --- Initialize components for Routine "happy_rating" ---
    happy_text = visual.TextStim(win=win, name='happy_text',
        text='How happy do you feel right now?',
        font='Arial',
        pos=(0, 0.25), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    happy_slider = visual.Slider(win=win, name='happy_slider',
        startValue=None, size=(1.2, 0.1), pos=(0, 0.1), units=win.units,
        labels=["Not at All", "Extremely"], ticks=(1, 2, 3, 4, 5, 6, 7), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor=[-1.0000, -1.0000, -1.0000], markerColor='Red', lineColor=[-1.0000, -1.0000, -1.0000], colorSpace='rgb',
        font='Noto Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=-1, readOnly=False)
    space_text = visual.TextStim(win=win, name='space_text',
        text='Press SPACE when you have selected your answer.\n',
        font='Arial',
        pos=(0, -0.35), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    key_resp_2 = keyboard.Keyboard(deviceName='key_resp_2')
    
    # --- Initialize components for Routine "calm_rating" ---
    calm_text_2 = visual.TextStim(win=win, name='calm_text_2',
        text='How calm do you feel right now?',
        font='Arial',
        pos=(0, 0.25), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    calm_slider_2 = visual.Slider(win=win, name='calm_slider_2',
        startValue=None, size=(1.2, 0.1), pos=(0, 0.1), units=win.units,
        labels=["Not at All", "Extremely"], ticks=(1, 2, 3, 4, 5, 6, 7), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor=[-1.0000, -1.0000, -1.0000], markerColor='Red', lineColor=[-1.0000, -1.0000, -1.0000], colorSpace='rgb',
        font='Noto Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=-1, readOnly=False)
    space_text_2 = visual.TextStim(win=win, name='space_text_2',
        text='Press SPACE when you have selected your answer.\n',
        font='Arial',
        pos=(0, -0.35), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    key_resp_3 = keyboard.Keyboard(deviceName='key_resp_3')
    
    # --- Initialize components for Routine "alert_rating" ---
    alert_text_2 = visual.TextStim(win=win, name='alert_text_2',
        text='How alert do you feel right now?',
        font='Arial',
        pos=(0, 0.25), draggable=False, height=0.05, wrapWidth=1.5, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    alert_slider_2 = visual.Slider(win=win, name='alert_slider_2',
        startValue=None, size=(1.2, 0.1), pos=(0, 0.1), units=win.units,
        labels=["Not at All", "Extremely"], ticks=(1, 2, 3, 4, 5, 6, 7), granularity=0.0,
        style='rating', styleTweaks=(), opacity=None,
        labelColor=[-1.0000, -1.0000, -1.0000], markerColor='Red', lineColor=[-1.0000, -1.0000, -1.0000], colorSpace='rgb',
        font='Noto Sans', labelHeight=0.05,
        flip=False, ori=0.0, depth=-1, readOnly=False)
    space_text_3 = visual.TextStim(win=win, name='space_text_3',
        text='Press SPACE when you have selected your answer.\n',
        font='Arial',
        pos=(0, -0.35), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-2.0);
    key_resp_4 = keyboard.Keyboard(deviceName='key_resp_4')
    
    # --- Initialize components for Routine "thankyou" ---
    thankyou_text = visual.TextStim(win=win, name='thankyou_text',
        text='Thank you for participating!\nYour responses have been recorded.\nPress SPACE to end the experiment.\n',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color=[-1.0000, -1.0000, -1.0000], colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    end_key_resp = keyboard.Keyboard(deviceName='end_key_resp')
    
    # create some handy timers
    
    # global clock to track the time since experiment started
    if globalClock is None:
        # create a clock if not given one
        globalClock = core.Clock()
    if isinstance(globalClock, str):
        # if given a string, make a clock accoridng to it
        if globalClock == 'float':
            # get timestamps as a simple value
            globalClock = core.Clock(format='float')
        elif globalClock == 'iso':
            # get timestamps in ISO format
            globalClock = core.Clock(format='%Y-%m-%d_%H:%M:%S.%f%z')
        else:
            # get timestamps in a custom format
            globalClock = core.Clock(format=globalClock)
    if ioServer is not None:
        ioServer.syncClock(globalClock)
    logging.setDefaultClock(globalClock)
    # routine timer to track time remaining of each (possibly non-slip) routine
    routineTimer = core.Clock()
    win.flip()  # flip window to reset last flip timer
    # store the exact time the global clock started
    expInfo['expStart'] = data.getDateStr(
        format='%Y-%m-%d %Hh%M.%S.%f %z', fractionalSecondDigits=6
    )
    
    # --- Prepare to start Routine "instructions" ---
    # create an object to store info about Routine instructions
    instructions = data.Routine(
        name='instructions',
        components=[text, key_instructions],
    )
    instructions.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_instructions
    key_instructions.keys = []
    key_instructions.rt = []
    _key_instructions_allKeys = []
    # store start times for instructions
    instructions.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    instructions.tStart = globalClock.getTime(format='float')
    instructions.status = STARTED
    thisExp.addData('instructions.started', instructions.tStart)
    instructions.maxDuration = None
    # keep track of which components have finished
    instructionsComponents = instructions.components
    for thisComponent in instructions.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "instructions" ---
    instructions.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *text* updates
        
        # if text is starting this frame...
        if text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text.frameNStart = frameN  # exact frame index
            text.tStart = t  # local t and not account for scr refresh
            text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'text.started')
            # update status
            text.status = STARTED
            text.setAutoDraw(True)
        
        # if text is active this frame...
        if text.status == STARTED:
            # update params
            pass
        
        # *key_instructions* updates
        waitOnFlip = False
        
        # if key_instructions is starting this frame...
        if key_instructions.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_instructions.frameNStart = frameN  # exact frame index
            key_instructions.tStart = t  # local t and not account for scr refresh
            key_instructions.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_instructions, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_instructions.started')
            # update status
            key_instructions.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_instructions.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_instructions.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_instructions.status == STARTED and not waitOnFlip:
            theseKeys = key_instructions.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_instructions_allKeys.extend(theseKeys)
            if len(_key_instructions_allKeys):
                key_instructions.keys = _key_instructions_allKeys[-1].name  # just the last key pressed
                key_instructions.rt = _key_instructions_allKeys[-1].rt
                key_instructions.duration = _key_instructions_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=instructions,
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            instructions.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in instructions.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "instructions" ---
    for thisComponent in instructions.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for instructions
    instructions.tStop = globalClock.getTime(format='float')
    instructions.tStopRefresh = tThisFlipGlobal
    thisExp.addData('instructions.stopped', instructions.tStop)
    # check responses
    if key_instructions.keys in ['', [], None]:  # No response was made
        key_instructions.keys = None
    thisExp.addData('key_instructions.keys',key_instructions.keys)
    if key_instructions.keys != None:  # we had a response
        thisExp.addData('key_instructions.rt', key_instructions.rt)
        thisExp.addData('key_instructions.duration', key_instructions.duration)
    thisExp.nextEntry()
    # the Routine "instructions" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "pre_mood_intro" ---
    # create an object to store info about Routine pre_mood_intro
    pre_mood_intro = data.Routine(
        name='pre_mood_intro',
        components=[mood_intro_text_2, mood_intro_key_2],
    )
    pre_mood_intro.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for mood_intro_key_2
    mood_intro_key_2.keys = []
    mood_intro_key_2.rt = []
    _mood_intro_key_2_allKeys = []
    # store start times for pre_mood_intro
    pre_mood_intro.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    pre_mood_intro.tStart = globalClock.getTime(format='float')
    pre_mood_intro.status = STARTED
    thisExp.addData('pre_mood_intro.started', pre_mood_intro.tStart)
    pre_mood_intro.maxDuration = None
    # keep track of which components have finished
    pre_mood_introComponents = pre_mood_intro.components
    for thisComponent in pre_mood_intro.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "pre_mood_intro" ---
    pre_mood_intro.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *mood_intro_text_2* updates
        
        # if mood_intro_text_2 is starting this frame...
        if mood_intro_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            mood_intro_text_2.frameNStart = frameN  # exact frame index
            mood_intro_text_2.tStart = t  # local t and not account for scr refresh
            mood_intro_text_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(mood_intro_text_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'mood_intro_text_2.started')
            # update status
            mood_intro_text_2.status = STARTED
            mood_intro_text_2.setAutoDraw(True)
        
        # if mood_intro_text_2 is active this frame...
        if mood_intro_text_2.status == STARTED:
            # update params
            pass
        
        # *mood_intro_key_2* updates
        waitOnFlip = False
        
        # if mood_intro_key_2 is starting this frame...
        if mood_intro_key_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            mood_intro_key_2.frameNStart = frameN  # exact frame index
            mood_intro_key_2.tStart = t  # local t and not account for scr refresh
            mood_intro_key_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(mood_intro_key_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'mood_intro_key_2.started')
            # update status
            mood_intro_key_2.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(mood_intro_key_2.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(mood_intro_key_2.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if mood_intro_key_2.status == STARTED and not waitOnFlip:
            theseKeys = mood_intro_key_2.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _mood_intro_key_2_allKeys.extend(theseKeys)
            if len(_mood_intro_key_2_allKeys):
                mood_intro_key_2.keys = _mood_intro_key_2_allKeys[-1].name  # just the last key pressed
                mood_intro_key_2.rt = _mood_intro_key_2_allKeys[-1].rt
                mood_intro_key_2.duration = _mood_intro_key_2_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=pre_mood_intro,
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            pre_mood_intro.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in pre_mood_intro.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "pre_mood_intro" ---
    for thisComponent in pre_mood_intro.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for pre_mood_intro
    pre_mood_intro.tStop = globalClock.getTime(format='float')
    pre_mood_intro.tStopRefresh = tThisFlipGlobal
    thisExp.addData('pre_mood_intro.stopped', pre_mood_intro.tStop)
    # check responses
    if mood_intro_key_2.keys in ['', [], None]:  # No response was made
        mood_intro_key_2.keys = None
    thisExp.addData('mood_intro_key_2.keys',mood_intro_key_2.keys)
    if mood_intro_key_2.keys != None:  # we had a response
        thisExp.addData('mood_intro_key_2.rt', mood_intro_key_2.rt)
        thisExp.addData('mood_intro_key_2.duration', mood_intro_key_2.duration)
    thisExp.nextEntry()
    # the Routine "pre_mood_intro" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "pre_happy_rating" ---
    # create an object to store info about Routine pre_happy_rating
    pre_happy_rating = data.Routine(
        name='pre_happy_rating',
        components=[happy_text_2, happy_slider_2, space_text_4, key_resp_5],
    )
    pre_happy_rating.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    happy_slider_2.reset()
    # create starting attributes for key_resp_5
    key_resp_5.keys = []
    key_resp_5.rt = []
    _key_resp_5_allKeys = []
    # store start times for pre_happy_rating
    pre_happy_rating.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    pre_happy_rating.tStart = globalClock.getTime(format='float')
    pre_happy_rating.status = STARTED
    thisExp.addData('pre_happy_rating.started', pre_happy_rating.tStart)
    pre_happy_rating.maxDuration = None
    # keep track of which components have finished
    pre_happy_ratingComponents = pre_happy_rating.components
    for thisComponent in pre_happy_rating.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "pre_happy_rating" ---
    pre_happy_rating.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *happy_text_2* updates
        
        # if happy_text_2 is starting this frame...
        if happy_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            happy_text_2.frameNStart = frameN  # exact frame index
            happy_text_2.tStart = t  # local t and not account for scr refresh
            happy_text_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(happy_text_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'happy_text_2.started')
            # update status
            happy_text_2.status = STARTED
            happy_text_2.setAutoDraw(True)
        
        # if happy_text_2 is active this frame...
        if happy_text_2.status == STARTED:
            # update params
            pass
        
        # *happy_slider_2* updates
        
        # if happy_slider_2 is starting this frame...
        if happy_slider_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            happy_slider_2.frameNStart = frameN  # exact frame index
            happy_slider_2.tStart = t  # local t and not account for scr refresh
            happy_slider_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(happy_slider_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'happy_slider_2.started')
            # update status
            happy_slider_2.status = STARTED
            happy_slider_2.setAutoDraw(True)
        
        # if happy_slider_2 is active this frame...
        if happy_slider_2.status == STARTED:
            # update params
            pass
        
        # *space_text_4* updates
        
        # if space_text_4 is starting this frame...
        if space_text_4.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            space_text_4.frameNStart = frameN  # exact frame index
            space_text_4.tStart = t  # local t and not account for scr refresh
            space_text_4.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(space_text_4, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'space_text_4.started')
            # update status
            space_text_4.status = STARTED
            space_text_4.setAutoDraw(True)
        
        # if space_text_4 is active this frame...
        if space_text_4.status == STARTED:
            # update params
            pass
        
        # *key_resp_5* updates
        waitOnFlip = False
        
        # if key_resp_5 is starting this frame...
        if key_resp_5.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_5.frameNStart = frameN  # exact frame index
            key_resp_5.tStart = t  # local t and not account for scr refresh
            key_resp_5.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_5, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_5.started')
            # update status
            key_resp_5.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_5.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_5.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_5.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_5.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_5_allKeys.extend(theseKeys)
            if len(_key_resp_5_allKeys):
                key_resp_5.keys = _key_resp_5_allKeys[-1].name  # just the last key pressed
                key_resp_5.rt = _key_resp_5_allKeys[-1].rt
                key_resp_5.duration = _key_resp_5_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=pre_happy_rating,
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            pre_happy_rating.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in pre_happy_rating.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "pre_happy_rating" ---
    for thisComponent in pre_happy_rating.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for pre_happy_rating
    pre_happy_rating.tStop = globalClock.getTime(format='float')
    pre_happy_rating.tStopRefresh = tThisFlipGlobal
    thisExp.addData('pre_happy_rating.stopped', pre_happy_rating.tStop)
    thisExp.addData('happy_slider_2.response', happy_slider_2.getRating())
    thisExp.addData('happy_slider_2.rt', happy_slider_2.getRT())
    # check responses
    if key_resp_5.keys in ['', [], None]:  # No response was made
        key_resp_5.keys = None
    thisExp.addData('key_resp_5.keys',key_resp_5.keys)
    if key_resp_5.keys != None:  # we had a response
        thisExp.addData('key_resp_5.rt', key_resp_5.rt)
        thisExp.addData('key_resp_5.duration', key_resp_5.duration)
    thisExp.nextEntry()
    # the Routine "pre_happy_rating" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "pre_calm_rating" ---
    # create an object to store info about Routine pre_calm_rating
    pre_calm_rating = data.Routine(
        name='pre_calm_rating',
        components=[calm_text, calm_slider, space_text_5, key_resp_6],
    )
    pre_calm_rating.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    calm_slider.reset()
    # create starting attributes for key_resp_6
    key_resp_6.keys = []
    key_resp_6.rt = []
    _key_resp_6_allKeys = []
    # store start times for pre_calm_rating
    pre_calm_rating.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    pre_calm_rating.tStart = globalClock.getTime(format='float')
    pre_calm_rating.status = STARTED
    thisExp.addData('pre_calm_rating.started', pre_calm_rating.tStart)
    pre_calm_rating.maxDuration = None
    # keep track of which components have finished
    pre_calm_ratingComponents = pre_calm_rating.components
    for thisComponent in pre_calm_rating.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "pre_calm_rating" ---
    pre_calm_rating.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *calm_text* updates
        
        # if calm_text is starting this frame...
        if calm_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            calm_text.frameNStart = frameN  # exact frame index
            calm_text.tStart = t  # local t and not account for scr refresh
            calm_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(calm_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'calm_text.started')
            # update status
            calm_text.status = STARTED
            calm_text.setAutoDraw(True)
        
        # if calm_text is active this frame...
        if calm_text.status == STARTED:
            # update params
            pass
        
        # *calm_slider* updates
        
        # if calm_slider is starting this frame...
        if calm_slider.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            calm_slider.frameNStart = frameN  # exact frame index
            calm_slider.tStart = t  # local t and not account for scr refresh
            calm_slider.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(calm_slider, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'calm_slider.started')
            # update status
            calm_slider.status = STARTED
            calm_slider.setAutoDraw(True)
        
        # if calm_slider is active this frame...
        if calm_slider.status == STARTED:
            # update params
            pass
        
        # *space_text_5* updates
        
        # if space_text_5 is starting this frame...
        if space_text_5.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            space_text_5.frameNStart = frameN  # exact frame index
            space_text_5.tStart = t  # local t and not account for scr refresh
            space_text_5.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(space_text_5, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'space_text_5.started')
            # update status
            space_text_5.status = STARTED
            space_text_5.setAutoDraw(True)
        
        # if space_text_5 is active this frame...
        if space_text_5.status == STARTED:
            # update params
            pass
        
        # *key_resp_6* updates
        waitOnFlip = False
        
        # if key_resp_6 is starting this frame...
        if key_resp_6.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_6.frameNStart = frameN  # exact frame index
            key_resp_6.tStart = t  # local t and not account for scr refresh
            key_resp_6.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_6, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_6.started')
            # update status
            key_resp_6.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_6.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_6.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_6.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_6.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_6_allKeys.extend(theseKeys)
            if len(_key_resp_6_allKeys):
                key_resp_6.keys = _key_resp_6_allKeys[-1].name  # just the last key pressed
                key_resp_6.rt = _key_resp_6_allKeys[-1].rt
                key_resp_6.duration = _key_resp_6_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=pre_calm_rating,
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            pre_calm_rating.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in pre_calm_rating.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "pre_calm_rating" ---
    for thisComponent in pre_calm_rating.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for pre_calm_rating
    pre_calm_rating.tStop = globalClock.getTime(format='float')
    pre_calm_rating.tStopRefresh = tThisFlipGlobal
    thisExp.addData('pre_calm_rating.stopped', pre_calm_rating.tStop)
    thisExp.addData('calm_slider.response', calm_slider.getRating())
    thisExp.addData('calm_slider.rt', calm_slider.getRT())
    # check responses
    if key_resp_6.keys in ['', [], None]:  # No response was made
        key_resp_6.keys = None
    thisExp.addData('key_resp_6.keys',key_resp_6.keys)
    if key_resp_6.keys != None:  # we had a response
        thisExp.addData('key_resp_6.rt', key_resp_6.rt)
        thisExp.addData('key_resp_6.duration', key_resp_6.duration)
    thisExp.nextEntry()
    # the Routine "pre_calm_rating" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "pre_alert_rating" ---
    # create an object to store info about Routine pre_alert_rating
    pre_alert_rating = data.Routine(
        name='pre_alert_rating',
        components=[alert_text, alert_slider, space_text_6, key_resp_7],
    )
    pre_alert_rating.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    alert_slider.reset()
    # create starting attributes for key_resp_7
    key_resp_7.keys = []
    key_resp_7.rt = []
    _key_resp_7_allKeys = []
    # store start times for pre_alert_rating
    pre_alert_rating.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    pre_alert_rating.tStart = globalClock.getTime(format='float')
    pre_alert_rating.status = STARTED
    thisExp.addData('pre_alert_rating.started', pre_alert_rating.tStart)
    pre_alert_rating.maxDuration = None
    # keep track of which components have finished
    pre_alert_ratingComponents = pre_alert_rating.components
    for thisComponent in pre_alert_rating.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "pre_alert_rating" ---
    pre_alert_rating.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *alert_text* updates
        
        # if alert_text is starting this frame...
        if alert_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            alert_text.frameNStart = frameN  # exact frame index
            alert_text.tStart = t  # local t and not account for scr refresh
            alert_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(alert_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'alert_text.started')
            # update status
            alert_text.status = STARTED
            alert_text.setAutoDraw(True)
        
        # if alert_text is active this frame...
        if alert_text.status == STARTED:
            # update params
            pass
        
        # *alert_slider* updates
        
        # if alert_slider is starting this frame...
        if alert_slider.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            alert_slider.frameNStart = frameN  # exact frame index
            alert_slider.tStart = t  # local t and not account for scr refresh
            alert_slider.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(alert_slider, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'alert_slider.started')
            # update status
            alert_slider.status = STARTED
            alert_slider.setAutoDraw(True)
        
        # if alert_slider is active this frame...
        if alert_slider.status == STARTED:
            # update params
            pass
        
        # *space_text_6* updates
        
        # if space_text_6 is starting this frame...
        if space_text_6.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            space_text_6.frameNStart = frameN  # exact frame index
            space_text_6.tStart = t  # local t and not account for scr refresh
            space_text_6.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(space_text_6, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'space_text_6.started')
            # update status
            space_text_6.status = STARTED
            space_text_6.setAutoDraw(True)
        
        # if space_text_6 is active this frame...
        if space_text_6.status == STARTED:
            # update params
            pass
        
        # *key_resp_7* updates
        waitOnFlip = False
        
        # if key_resp_7 is starting this frame...
        if key_resp_7.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_7.frameNStart = frameN  # exact frame index
            key_resp_7.tStart = t  # local t and not account for scr refresh
            key_resp_7.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_7, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_7.started')
            # update status
            key_resp_7.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_7.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_7.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_7.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_7.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_7_allKeys.extend(theseKeys)
            if len(_key_resp_7_allKeys):
                key_resp_7.keys = _key_resp_7_allKeys[-1].name  # just the last key pressed
                key_resp_7.rt = _key_resp_7_allKeys[-1].rt
                key_resp_7.duration = _key_resp_7_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=pre_alert_rating,
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            pre_alert_rating.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in pre_alert_rating.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "pre_alert_rating" ---
    for thisComponent in pre_alert_rating.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for pre_alert_rating
    pre_alert_rating.tStop = globalClock.getTime(format='float')
    pre_alert_rating.tStopRefresh = tThisFlipGlobal
    thisExp.addData('pre_alert_rating.stopped', pre_alert_rating.tStop)
    thisExp.addData('alert_slider.response', alert_slider.getRating())
    thisExp.addData('alert_slider.rt', alert_slider.getRT())
    # check responses
    if key_resp_7.keys in ['', [], None]:  # No response was made
        key_resp_7.keys = None
    thisExp.addData('key_resp_7.keys',key_resp_7.keys)
    if key_resp_7.keys != None:  # we had a response
        thisExp.addData('key_resp_7.rt', key_resp_7.rt)
        thisExp.addData('key_resp_7.duration', key_resp_7.duration)
    thisExp.nextEntry()
    # the Routine "pre_alert_rating" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "task_instructions" ---
    # create an object to store info about Routine task_instructions
    task_instructions = data.Routine(
        name='task_instructions',
        components=[text_2, key_instructions_2],
    )
    task_instructions.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_instructions_2
    key_instructions_2.keys = []
    key_instructions_2.rt = []
    _key_instructions_2_allKeys = []
    # store start times for task_instructions
    task_instructions.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    task_instructions.tStart = globalClock.getTime(format='float')
    task_instructions.status = STARTED
    thisExp.addData('task_instructions.started', task_instructions.tStart)
    task_instructions.maxDuration = None
    # keep track of which components have finished
    task_instructionsComponents = task_instructions.components
    for thisComponent in task_instructions.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "task_instructions" ---
    task_instructions.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *text_2* updates
        
        # if text_2 is starting this frame...
        if text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text_2.frameNStart = frameN  # exact frame index
            text_2.tStart = t  # local t and not account for scr refresh
            text_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'text_2.started')
            # update status
            text_2.status = STARTED
            text_2.setAutoDraw(True)
        
        # if text_2 is active this frame...
        if text_2.status == STARTED:
            # update params
            pass
        
        # *key_instructions_2* updates
        waitOnFlip = False
        
        # if key_instructions_2 is starting this frame...
        if key_instructions_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_instructions_2.frameNStart = frameN  # exact frame index
            key_instructions_2.tStart = t  # local t and not account for scr refresh
            key_instructions_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_instructions_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_instructions_2.started')
            # update status
            key_instructions_2.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_instructions_2.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_instructions_2.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_instructions_2.status == STARTED and not waitOnFlip:
            theseKeys = key_instructions_2.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_instructions_2_allKeys.extend(theseKeys)
            if len(_key_instructions_2_allKeys):
                key_instructions_2.keys = _key_instructions_2_allKeys[-1].name  # just the last key pressed
                key_instructions_2.rt = _key_instructions_2_allKeys[-1].rt
                key_instructions_2.duration = _key_instructions_2_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=task_instructions,
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            task_instructions.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in task_instructions.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "task_instructions" ---
    for thisComponent in task_instructions.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for task_instructions
    task_instructions.tStop = globalClock.getTime(format='float')
    task_instructions.tStopRefresh = tThisFlipGlobal
    thisExp.addData('task_instructions.stopped', task_instructions.tStop)
    # check responses
    if key_instructions_2.keys in ['', [], None]:  # No response was made
        key_instructions_2.keys = None
    thisExp.addData('key_instructions_2.keys',key_instructions_2.keys)
    if key_instructions_2.keys != None:  # we had a response
        thisExp.addData('key_instructions_2.rt', key_instructions_2.rt)
        thisExp.addData('key_instructions_2.duration', key_instructions_2.duration)
    thisExp.nextEntry()
    # the Routine "task_instructions" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    trials_loop = data.TrialHandler2(
        name='trials_loop',
        nReps=1.0, 
        method='random', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=data.importConditions('Conditions.csv'), 
        seed=None, 
    )
    thisExp.addLoop(trials_loop)  # add the loop to the experiment
    thisTrials_loop = trials_loop.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisTrials_loop.rgb)
    if thisTrials_loop != None:
        for paramName in thisTrials_loop:
            globals()[paramName] = thisTrials_loop[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    for thisTrials_loop in trials_loop:
        trials_loop.status = STARTED
        if hasattr(thisTrials_loop, 'status'):
            thisTrials_loop.status = STARTED
        currentLoop = trials_loop
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisTrials_loop.rgb)
        if thisTrials_loop != None:
            for paramName in thisTrials_loop:
                globals()[paramName] = thisTrials_loop[paramName]
        
        # --- Prepare to start Routine "trial" ---
        # create an object to store info about Routine trial
        trial = data.Routine(
            name='trial',
            components=[key_resp, navon_image],
        )
        trial.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # create starting attributes for key_resp
        key_resp.keys = []
        key_resp.rt = []
        _key_resp_allKeys = []
        navon_image.setImage(image_file)
        # store start times for trial
        trial.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        trial.tStart = globalClock.getTime(format='float')
        trial.status = STARTED
        thisExp.addData('trial.started', trial.tStart)
        trial.maxDuration = None
        # keep track of which components have finished
        trialComponents = trial.components
        for thisComponent in trial.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "trial" ---
        trial.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # if trial has changed, end Routine now
            if hasattr(thisTrials_loop, 'status') and thisTrials_loop.status == STOPPING:
                continueRoutine = False
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *key_resp* updates
            waitOnFlip = False
            
            # if key_resp is starting this frame...
            if key_resp.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp.frameNStart = frameN  # exact frame index
                key_resp.tStart = t  # local t and not account for scr refresh
                key_resp.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp.started')
                # update status
                key_resp.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp.status == STARTED and not waitOnFlip:
                theseKeys = key_resp.getKeys(keyList=['h','s'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_allKeys.extend(theseKeys)
                if len(_key_resp_allKeys):
                    key_resp.keys = _key_resp_allKeys[-1].name  # just the last key pressed
                    key_resp.rt = _key_resp_allKeys[-1].rt
                    key_resp.duration = _key_resp_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # *navon_image* updates
            
            # if navon_image is starting this frame...
            if navon_image.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                navon_image.frameNStart = frameN  # exact frame index
                navon_image.tStart = t  # local t and not account for scr refresh
                navon_image.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(navon_image, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'navon_image.started')
                # update status
                navon_image.status = STARTED
                navon_image.setAutoDraw(True)
            
            # if navon_image is active this frame...
            if navon_image.status == STARTED:
                # update params
                pass
            
            # if navon_image is stopping this frame...
            if navon_image.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > navon_image.tStartRefresh + 1.0-frameTolerance:
                    # keep track of stop time/frame for later
                    navon_image.tStop = t  # not accounting for scr refresh
                    navon_image.tStopRefresh = tThisFlipGlobal  # on global time
                    navon_image.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'navon_image.stopped')
                    # update status
                    navon_image.status = FINISHED
                    navon_image.setAutoDraw(False)
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer, globalClock], 
                    currentRoutine=trial,
                )
                # skip the frame we paused on
                continue
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                trial.forceEnded = routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in trial.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "trial" ---
        for thisComponent in trial.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for trial
        trial.tStop = globalClock.getTime(format='float')
        trial.tStopRefresh = tThisFlipGlobal
        thisExp.addData('trial.stopped', trial.tStop)
        # check responses
        if key_resp.keys in ['', [], None]:  # No response was made
            key_resp.keys = None
        trials_loop.addData('key_resp.keys',key_resp.keys)
        if key_resp.keys != None:  # we had a response
            trials_loop.addData('key_resp.rt', key_resp.rt)
            trials_loop.addData('key_resp.duration', key_resp.duration)
        # the Routine "trial" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        # mark thisTrials_loop as finished
        if hasattr(thisTrials_loop, 'status'):
            thisTrials_loop.status = FINISHED
        # if awaiting a pause, pause now
        if trials_loop.status == PAUSED:
            thisExp.status = PAUSED
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[globalClock], 
            )
            # once done pausing, restore running status
            trials_loop.status = STARTED
        thisExp.nextEntry()
        
    # completed 1.0 repeats of 'trials_loop'
    trials_loop.status = FINISHED
    
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    # --- Prepare to start Routine "mood_intro" ---
    # create an object to store info about Routine mood_intro
    mood_intro = data.Routine(
        name='mood_intro',
        components=[mood_intro_text, mood_intro_key],
    )
    mood_intro.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for mood_intro_key
    mood_intro_key.keys = []
    mood_intro_key.rt = []
    _mood_intro_key_allKeys = []
    # store start times for mood_intro
    mood_intro.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    mood_intro.tStart = globalClock.getTime(format='float')
    mood_intro.status = STARTED
    thisExp.addData('mood_intro.started', mood_intro.tStart)
    mood_intro.maxDuration = None
    # keep track of which components have finished
    mood_introComponents = mood_intro.components
    for thisComponent in mood_intro.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "mood_intro" ---
    mood_intro.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *mood_intro_text* updates
        
        # if mood_intro_text is starting this frame...
        if mood_intro_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            mood_intro_text.frameNStart = frameN  # exact frame index
            mood_intro_text.tStart = t  # local t and not account for scr refresh
            mood_intro_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(mood_intro_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'mood_intro_text.started')
            # update status
            mood_intro_text.status = STARTED
            mood_intro_text.setAutoDraw(True)
        
        # if mood_intro_text is active this frame...
        if mood_intro_text.status == STARTED:
            # update params
            pass
        
        # *mood_intro_key* updates
        waitOnFlip = False
        
        # if mood_intro_key is starting this frame...
        if mood_intro_key.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            mood_intro_key.frameNStart = frameN  # exact frame index
            mood_intro_key.tStart = t  # local t and not account for scr refresh
            mood_intro_key.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(mood_intro_key, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'mood_intro_key.started')
            # update status
            mood_intro_key.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(mood_intro_key.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(mood_intro_key.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if mood_intro_key.status == STARTED and not waitOnFlip:
            theseKeys = mood_intro_key.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _mood_intro_key_allKeys.extend(theseKeys)
            if len(_mood_intro_key_allKeys):
                mood_intro_key.keys = _mood_intro_key_allKeys[-1].name  # just the last key pressed
                mood_intro_key.rt = _mood_intro_key_allKeys[-1].rt
                mood_intro_key.duration = _mood_intro_key_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=mood_intro,
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            mood_intro.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in mood_intro.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "mood_intro" ---
    for thisComponent in mood_intro.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for mood_intro
    mood_intro.tStop = globalClock.getTime(format='float')
    mood_intro.tStopRefresh = tThisFlipGlobal
    thisExp.addData('mood_intro.stopped', mood_intro.tStop)
    # check responses
    if mood_intro_key.keys in ['', [], None]:  # No response was made
        mood_intro_key.keys = None
    thisExp.addData('mood_intro_key.keys',mood_intro_key.keys)
    if mood_intro_key.keys != None:  # we had a response
        thisExp.addData('mood_intro_key.rt', mood_intro_key.rt)
        thisExp.addData('mood_intro_key.duration', mood_intro_key.duration)
    thisExp.nextEntry()
    # the Routine "mood_intro" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "happy_rating" ---
    # create an object to store info about Routine happy_rating
    happy_rating = data.Routine(
        name='happy_rating',
        components=[happy_text, happy_slider, space_text, key_resp_2],
    )
    happy_rating.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    happy_slider.reset()
    # create starting attributes for key_resp_2
    key_resp_2.keys = []
    key_resp_2.rt = []
    _key_resp_2_allKeys = []
    # store start times for happy_rating
    happy_rating.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    happy_rating.tStart = globalClock.getTime(format='float')
    happy_rating.status = STARTED
    thisExp.addData('happy_rating.started', happy_rating.tStart)
    happy_rating.maxDuration = None
    # keep track of which components have finished
    happy_ratingComponents = happy_rating.components
    for thisComponent in happy_rating.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "happy_rating" ---
    happy_rating.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *happy_text* updates
        
        # if happy_text is starting this frame...
        if happy_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            happy_text.frameNStart = frameN  # exact frame index
            happy_text.tStart = t  # local t and not account for scr refresh
            happy_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(happy_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'happy_text.started')
            # update status
            happy_text.status = STARTED
            happy_text.setAutoDraw(True)
        
        # if happy_text is active this frame...
        if happy_text.status == STARTED:
            # update params
            pass
        
        # *happy_slider* updates
        
        # if happy_slider is starting this frame...
        if happy_slider.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            happy_slider.frameNStart = frameN  # exact frame index
            happy_slider.tStart = t  # local t and not account for scr refresh
            happy_slider.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(happy_slider, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'happy_slider.started')
            # update status
            happy_slider.status = STARTED
            happy_slider.setAutoDraw(True)
        
        # if happy_slider is active this frame...
        if happy_slider.status == STARTED:
            # update params
            pass
        
        # *space_text* updates
        
        # if space_text is starting this frame...
        if space_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            space_text.frameNStart = frameN  # exact frame index
            space_text.tStart = t  # local t and not account for scr refresh
            space_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(space_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'space_text.started')
            # update status
            space_text.status = STARTED
            space_text.setAutoDraw(True)
        
        # if space_text is active this frame...
        if space_text.status == STARTED:
            # update params
            pass
        
        # *key_resp_2* updates
        waitOnFlip = False
        
        # if key_resp_2 is starting this frame...
        if key_resp_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_2.frameNStart = frameN  # exact frame index
            key_resp_2.tStart = t  # local t and not account for scr refresh
            key_resp_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_2.started')
            # update status
            key_resp_2.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_2.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_2.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_2.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_2.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_2_allKeys.extend(theseKeys)
            if len(_key_resp_2_allKeys):
                key_resp_2.keys = _key_resp_2_allKeys[-1].name  # just the last key pressed
                key_resp_2.rt = _key_resp_2_allKeys[-1].rt
                key_resp_2.duration = _key_resp_2_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=happy_rating,
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            happy_rating.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in happy_rating.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "happy_rating" ---
    for thisComponent in happy_rating.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for happy_rating
    happy_rating.tStop = globalClock.getTime(format='float')
    happy_rating.tStopRefresh = tThisFlipGlobal
    thisExp.addData('happy_rating.stopped', happy_rating.tStop)
    thisExp.addData('happy_slider.response', happy_slider.getRating())
    thisExp.addData('happy_slider.rt', happy_slider.getRT())
    # check responses
    if key_resp_2.keys in ['', [], None]:  # No response was made
        key_resp_2.keys = None
    thisExp.addData('key_resp_2.keys',key_resp_2.keys)
    if key_resp_2.keys != None:  # we had a response
        thisExp.addData('key_resp_2.rt', key_resp_2.rt)
        thisExp.addData('key_resp_2.duration', key_resp_2.duration)
    thisExp.nextEntry()
    # the Routine "happy_rating" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "calm_rating" ---
    # create an object to store info about Routine calm_rating
    calm_rating = data.Routine(
        name='calm_rating',
        components=[calm_text_2, calm_slider_2, space_text_2, key_resp_3],
    )
    calm_rating.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    calm_slider_2.reset()
    # create starting attributes for key_resp_3
    key_resp_3.keys = []
    key_resp_3.rt = []
    _key_resp_3_allKeys = []
    # store start times for calm_rating
    calm_rating.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    calm_rating.tStart = globalClock.getTime(format='float')
    calm_rating.status = STARTED
    thisExp.addData('calm_rating.started', calm_rating.tStart)
    calm_rating.maxDuration = None
    # keep track of which components have finished
    calm_ratingComponents = calm_rating.components
    for thisComponent in calm_rating.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "calm_rating" ---
    calm_rating.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *calm_text_2* updates
        
        # if calm_text_2 is starting this frame...
        if calm_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            calm_text_2.frameNStart = frameN  # exact frame index
            calm_text_2.tStart = t  # local t and not account for scr refresh
            calm_text_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(calm_text_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'calm_text_2.started')
            # update status
            calm_text_2.status = STARTED
            calm_text_2.setAutoDraw(True)
        
        # if calm_text_2 is active this frame...
        if calm_text_2.status == STARTED:
            # update params
            pass
        
        # *calm_slider_2* updates
        
        # if calm_slider_2 is starting this frame...
        if calm_slider_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            calm_slider_2.frameNStart = frameN  # exact frame index
            calm_slider_2.tStart = t  # local t and not account for scr refresh
            calm_slider_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(calm_slider_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'calm_slider_2.started')
            # update status
            calm_slider_2.status = STARTED
            calm_slider_2.setAutoDraw(True)
        
        # if calm_slider_2 is active this frame...
        if calm_slider_2.status == STARTED:
            # update params
            pass
        
        # *space_text_2* updates
        
        # if space_text_2 is starting this frame...
        if space_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            space_text_2.frameNStart = frameN  # exact frame index
            space_text_2.tStart = t  # local t and not account for scr refresh
            space_text_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(space_text_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'space_text_2.started')
            # update status
            space_text_2.status = STARTED
            space_text_2.setAutoDraw(True)
        
        # if space_text_2 is active this frame...
        if space_text_2.status == STARTED:
            # update params
            pass
        
        # *key_resp_3* updates
        waitOnFlip = False
        
        # if key_resp_3 is starting this frame...
        if key_resp_3.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_3.frameNStart = frameN  # exact frame index
            key_resp_3.tStart = t  # local t and not account for scr refresh
            key_resp_3.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_3, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_3.started')
            # update status
            key_resp_3.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_3.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_3.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_3.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_3.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_3_allKeys.extend(theseKeys)
            if len(_key_resp_3_allKeys):
                key_resp_3.keys = _key_resp_3_allKeys[-1].name  # just the last key pressed
                key_resp_3.rt = _key_resp_3_allKeys[-1].rt
                key_resp_3.duration = _key_resp_3_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=calm_rating,
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            calm_rating.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in calm_rating.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "calm_rating" ---
    for thisComponent in calm_rating.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for calm_rating
    calm_rating.tStop = globalClock.getTime(format='float')
    calm_rating.tStopRefresh = tThisFlipGlobal
    thisExp.addData('calm_rating.stopped', calm_rating.tStop)
    thisExp.addData('calm_slider_2.response', calm_slider_2.getRating())
    thisExp.addData('calm_slider_2.rt', calm_slider_2.getRT())
    # check responses
    if key_resp_3.keys in ['', [], None]:  # No response was made
        key_resp_3.keys = None
    thisExp.addData('key_resp_3.keys',key_resp_3.keys)
    if key_resp_3.keys != None:  # we had a response
        thisExp.addData('key_resp_3.rt', key_resp_3.rt)
        thisExp.addData('key_resp_3.duration', key_resp_3.duration)
    thisExp.nextEntry()
    # the Routine "calm_rating" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "alert_rating" ---
    # create an object to store info about Routine alert_rating
    alert_rating = data.Routine(
        name='alert_rating',
        components=[alert_text_2, alert_slider_2, space_text_3, key_resp_4],
    )
    alert_rating.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    alert_slider_2.reset()
    # create starting attributes for key_resp_4
    key_resp_4.keys = []
    key_resp_4.rt = []
    _key_resp_4_allKeys = []
    # store start times for alert_rating
    alert_rating.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    alert_rating.tStart = globalClock.getTime(format='float')
    alert_rating.status = STARTED
    thisExp.addData('alert_rating.started', alert_rating.tStart)
    alert_rating.maxDuration = None
    # keep track of which components have finished
    alert_ratingComponents = alert_rating.components
    for thisComponent in alert_rating.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "alert_rating" ---
    alert_rating.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *alert_text_2* updates
        
        # if alert_text_2 is starting this frame...
        if alert_text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            alert_text_2.frameNStart = frameN  # exact frame index
            alert_text_2.tStart = t  # local t and not account for scr refresh
            alert_text_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(alert_text_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'alert_text_2.started')
            # update status
            alert_text_2.status = STARTED
            alert_text_2.setAutoDraw(True)
        
        # if alert_text_2 is active this frame...
        if alert_text_2.status == STARTED:
            # update params
            pass
        
        # *alert_slider_2* updates
        
        # if alert_slider_2 is starting this frame...
        if alert_slider_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            alert_slider_2.frameNStart = frameN  # exact frame index
            alert_slider_2.tStart = t  # local t and not account for scr refresh
            alert_slider_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(alert_slider_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'alert_slider_2.started')
            # update status
            alert_slider_2.status = STARTED
            alert_slider_2.setAutoDraw(True)
        
        # if alert_slider_2 is active this frame...
        if alert_slider_2.status == STARTED:
            # update params
            pass
        
        # *space_text_3* updates
        
        # if space_text_3 is starting this frame...
        if space_text_3.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            space_text_3.frameNStart = frameN  # exact frame index
            space_text_3.tStart = t  # local t and not account for scr refresh
            space_text_3.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(space_text_3, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'space_text_3.started')
            # update status
            space_text_3.status = STARTED
            space_text_3.setAutoDraw(True)
        
        # if space_text_3 is active this frame...
        if space_text_3.status == STARTED:
            # update params
            pass
        
        # *key_resp_4* updates
        waitOnFlip = False
        
        # if key_resp_4 is starting this frame...
        if key_resp_4.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_4.frameNStart = frameN  # exact frame index
            key_resp_4.tStart = t  # local t and not account for scr refresh
            key_resp_4.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_4, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_4.started')
            # update status
            key_resp_4.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_4.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_4.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_4.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_4.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_4_allKeys.extend(theseKeys)
            if len(_key_resp_4_allKeys):
                key_resp_4.keys = _key_resp_4_allKeys[-1].name  # just the last key pressed
                key_resp_4.rt = _key_resp_4_allKeys[-1].rt
                key_resp_4.duration = _key_resp_4_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=alert_rating,
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            alert_rating.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in alert_rating.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "alert_rating" ---
    for thisComponent in alert_rating.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for alert_rating
    alert_rating.tStop = globalClock.getTime(format='float')
    alert_rating.tStopRefresh = tThisFlipGlobal
    thisExp.addData('alert_rating.stopped', alert_rating.tStop)
    thisExp.addData('alert_slider_2.response', alert_slider_2.getRating())
    thisExp.addData('alert_slider_2.rt', alert_slider_2.getRT())
    # check responses
    if key_resp_4.keys in ['', [], None]:  # No response was made
        key_resp_4.keys = None
    thisExp.addData('key_resp_4.keys',key_resp_4.keys)
    if key_resp_4.keys != None:  # we had a response
        thisExp.addData('key_resp_4.rt', key_resp_4.rt)
        thisExp.addData('key_resp_4.duration', key_resp_4.duration)
    thisExp.nextEntry()
    # the Routine "alert_rating" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "thankyou" ---
    # create an object to store info about Routine thankyou
    thankyou = data.Routine(
        name='thankyou',
        components=[thankyou_text, end_key_resp],
    )
    thankyou.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for end_key_resp
    end_key_resp.keys = []
    end_key_resp.rt = []
    _end_key_resp_allKeys = []
    # store start times for thankyou
    thankyou.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    thankyou.tStart = globalClock.getTime(format='float')
    thankyou.status = STARTED
    thisExp.addData('thankyou.started', thankyou.tStart)
    thankyou.maxDuration = None
    # keep track of which components have finished
    thankyouComponents = thankyou.components
    for thisComponent in thankyou.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "thankyou" ---
    thankyou.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *thankyou_text* updates
        
        # if thankyou_text is starting this frame...
        if thankyou_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            thankyou_text.frameNStart = frameN  # exact frame index
            thankyou_text.tStart = t  # local t and not account for scr refresh
            thankyou_text.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(thankyou_text, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'thankyou_text.started')
            # update status
            thankyou_text.status = STARTED
            thankyou_text.setAutoDraw(True)
        
        # if thankyou_text is active this frame...
        if thankyou_text.status == STARTED:
            # update params
            pass
        
        # *end_key_resp* updates
        waitOnFlip = False
        
        # if end_key_resp is starting this frame...
        if end_key_resp.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            end_key_resp.frameNStart = frameN  # exact frame index
            end_key_resp.tStart = t  # local t and not account for scr refresh
            end_key_resp.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(end_key_resp, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'end_key_resp.started')
            # update status
            end_key_resp.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(end_key_resp.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(end_key_resp.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if end_key_resp.status == STARTED and not waitOnFlip:
            theseKeys = end_key_resp.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
            _end_key_resp_allKeys.extend(theseKeys)
            if len(_end_key_resp_allKeys):
                end_key_resp.keys = _end_key_resp_allKeys[-1].name  # just the last key pressed
                end_key_resp.rt = _end_key_resp_allKeys[-1].rt
                end_key_resp.duration = _end_key_resp_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=thankyou,
            )
            # skip the frame we paused on
            continue
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            thankyou.forceEnded = routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in thankyou.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "thankyou" ---
    for thisComponent in thankyou.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for thankyou
    thankyou.tStop = globalClock.getTime(format='float')
    thankyou.tStopRefresh = tThisFlipGlobal
    thisExp.addData('thankyou.stopped', thankyou.tStop)
    # check responses
    if end_key_resp.keys in ['', [], None]:  # No response was made
        end_key_resp.keys = None
    thisExp.addData('end_key_resp.keys',end_key_resp.keys)
    if end_key_resp.keys != None:  # we had a response
        thisExp.addData('end_key_resp.rt', end_key_resp.rt)
        thisExp.addData('end_key_resp.duration', end_key_resp.duration)
    thisExp.nextEntry()
    # the Routine "thankyou" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # mark experiment as finished
    endExperiment(thisExp, win=win)


def saveData(thisExp):
    """
    Save data from this experiment
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    filename = thisExp.dataFileName
    # these shouldn't be strictly necessary (should auto-save)
    thisExp.saveAsWideText(filename + '.csv', delim='auto')
    thisExp.saveAsPickle(filename)


def endExperiment(thisExp, win=None):
    """
    End this experiment, performing final shut down operations.
    
    This function does NOT close the window or end the Python process - use `quit` for this.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    """
    if win is not None:
        # remove autodraw from all current components
        win.clearAutoDraw()
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed
        win.flip()
    # return console logger level to WARNING
    logging.console.setLevel(logging.WARNING)
    # mark experiment handler as finished
    thisExp.status = FINISHED
    # run any 'at exit' functions
    for fcn in runAtExit:
        fcn()
    logging.flush()


def quit(thisExp, win=None, thisSession=None):
    """
    Fully quit, closing the window and ending the Python process.
    
    Parameters
    ==========
    win : psychopy.visual.Window
        Window to close.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    thisExp.abort()  # or data files will save again on exit
    # make sure everything is closed down
    if win is not None:
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed before quitting
        win.flip()
        win.close()
    logging.flush()
    if thisSession is not None:
        thisSession.stop()
    # terminate Python process
    core.quit()


# if running this experiment as a script...
if __name__ == '__main__':
    # call all functions in order
    expInfo = showExpInfoDlg(expInfo=expInfo)
    thisExp = setupData(expInfo=expInfo)
    logFile = setupLogging(filename=thisExp.dataFileName)
    win = setupWindow(expInfo=expInfo)
    setupDevices(expInfo=expInfo, thisExp=thisExp, win=win)
    run(
        expInfo=expInfo, 
        thisExp=thisExp, 
        win=win,
        globalClock='float'
    )
    saveData(thisExp=thisExp)
    quit(thisExp=thisExp, win=win)
